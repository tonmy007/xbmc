/*
 *  Copyright (C) 2017-2018 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#include "VideoLayerBridgeDRMPRIME.h"

#include "ServiceBroker.h"
#include "cores/VideoPlayer/Buffers/VideoBufferDRMPRIME.h"
#include "utils/log.h"
#include "windowing/WinSystem.h"
#include "windowing/gbm/drm/DRMAtomic.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <drm_fourcc.h>
#include <gbm.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

extern "C"
{
#include <libavutil/dovi_meta.h>
}

using namespace KODI::WINDOWING::GBM;
using namespace DRMPRIME;

namespace
{

constexpr int DV_NUM_BUFS = 3;
constexpr int DV_NUM_WORKERS = 4;

uint32_t Mpeg2Crc32(const uint8_t* data, size_t len)
{
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i)
  {
    crc ^= (static_cast<uint32_t>(data[i]) << 24);
    for (int b = 0; b < 8; ++b)
      crc = (crc & 0x80000000u) ? ((crc << 1) ^ 0x04C11DB7u) : (crc << 1);
  }
  return crc;
}

inline void PutBe16(uint8_t* p, uint16_t v)
{
  p[0] = static_cast<uint8_t>(v >> 8);
  p[1] = static_cast<uint8_t>(v & 0xFFu);
}

inline void PutBe32(uint8_t* p, uint32_t v)
{
  p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[3] = static_cast<uint8_t>(v & 0xFFu);
}

void BuildCcmPacket128(const AVDOVIMetadata* m, uint8_t pkt[128])
{
  const AVDOVIColorMetadata* cm = av_dovi_get_color(m);
  const AVDOVIDmData* l1 = av_dovi_find_level(m, 1);
  const uint16_t min_pq = l1 ? l1->l1.min_pq : cm->source_min_pq;
  const uint16_t max_pq = l1 ? l1->l1.max_pq : cm->source_max_pq;
  const uint16_t avg_pq = l1 ? l1->l1.avg_pq : static_cast<uint16_t>((min_pq + max_pq) / 2);

  uint8_t md[82];
  size_t o = 0;
  md[o++] = 0;
  md[o++] = 1;
  for (int i = 0; i < 9; ++i)
  {
    PutBe16(md + o, static_cast<uint16_t>(static_cast<int16_t>(cm->ycc_to_rgb_matrix[i].num)));
    o += 2;
  }
  for (int i = 0; i < 3; ++i)
  {
    PutBe32(md + o, static_cast<uint32_t>(cm->ycc_to_rgb_offset[i].num));
    o += 4;
  }
  for (int i = 0; i < 9; ++i)
  {
    PutBe16(md + o, static_cast<uint16_t>(static_cast<int16_t>(cm->rgb_to_lms_matrix[i].num)));
    o += 2;
  }
  PutBe16(md + o, cm->signal_eotf);
  o += 2;
  PutBe16(md + o, cm->signal_eotf_param0);
  o += 2;
  PutBe16(md + o, cm->signal_eotf_param1);
  o += 2;
  PutBe32(md + o, cm->signal_eotf_param2);
  o += 4;
  md[o++] = 12;
  md[o++] = cm->signal_color_space;
  md[o++] = 1;
  md[o++] = cm->signal_full_range_flag;
  PutBe16(md + o, cm->source_min_pq);
  o += 2;
  PutBe16(md + o, cm->source_max_pq);
  o += 2;
  PutBe16(md + o, cm->source_diagonal);
  o += 2;
  md[o++] = 1;
  PutBe32(md + o, 6);
  o += 4;
  md[o++] = 1;
  PutBe16(md + o, min_pq);
  o += 2;
  PutBe16(md + o, max_pq);
  o += 2;
  PutBe16(md + o, avg_pq);
  o += 2;

  std::memset(pkt, 0, 128);
  PutBe16(pkt + 3, static_cast<uint16_t>(o));
  std::memcpy(pkt + 5, md, o);
  PutBe32(pkt + 124, Mpeg2Crc32(pkt, 124));
}

bool BuildPreshiftedLuts(const AVDOVIMetadata* m,
                         uint32_t lutY[1024],
                         uint32_t lutCb[1024],
                         uint32_t lutCr[1024])
{
  const AVDOVIRpuDataHeader* h = av_dovi_get_header(m);
  const AVDOVIDataMapping* dm = av_dovi_get_mapping(m);
  const int bl_bits = h->bl_bit_depth ? h->bl_bit_depth : 10;
  const int denom = h->coef_log2_denom ? h->coef_log2_denom : 23;
  const int rshift = 4 + denom;
  bool isIdentity = true;

  uint32_t* luts[3] = {lutY, lutCb, lutCr};
  for (int c = 0; c < 3; ++c)
  {
    const AVDOVIReshapingCurve& cv = dm->curves[c];
    const int npieces = static_cast<int>(cv.num_pivots) - 1;
    uint32_t* dst = luts[c];
    const bool validCurve = (npieces >= 1 && npieces <= AV_DOVI_MAX_PIECES);
    const int p_min = validCurve ? cv.pivots[0] : 0;
    const int p_max = validCurve ? cv.pivots[npieces] : 1023;

    for (int raw_s = 0; raw_s < 1024; ++raw_s)
    {
      uint32_t v12 = static_cast<uint32_t>(raw_s << 2);
      if (validCurve)
      {
        const int s = std::clamp(raw_s, p_min, p_max);
        int pidx = npieces - 1;
        for (int i = 0; i < npieces; ++i)
        {
          if (s < static_cast<int>(cv.pivots[i + 1]))
          {
            pidx = i;
            break;
          }
        }
        if (cv.mapping_idc[pidx] == AV_DOVI_MAPPING_POLYNOMIAL)
        {
          const int order = cv.poly_order[pidx];
          int64_t ss = 1;
          int64_t vv = 0;
          int shift = 20;
          for (int i = 0; i <= order; ++i)
          {
            vv += static_cast<int64_t>(cv.poly_coef[pidx][i]) * (ss << shift);
            ss *= s;
            shift -= bl_bits;
          }
          if (vv < 0)
            vv = 0;
          int64_t v16 = vv >> rshift;
          if (v16 > 0xFFFF)
            v16 = 0xFFFF;
          v12 = static_cast<uint32_t>((v16 >> 4) & 0xFFF);
        }
      }
      if (v12 != static_cast<uint32_t>(raw_s << 2))
        isIdentity = false;
      if (c == 0)
        dst[raw_s] = 0xFF000000u | ((v12 & 0xFF0u) << 4) | (v12 & 0xFu);
      else
        dst[raw_s] = ((v12 & 0xFF0u) << 12) | ((v12 & 0xFu) << 4);
    }
  }
  return isIdentity;
}

inline uint32_t PackPxId(uint32_t y10, uint32_t c10)
{
  return 0xFF000000u | ((c10 & 0x3FCu) << 14) | ((y10 & 0x3FCu) << 6) | ((c10 & 0x3u) << 6) |
         ((y10 & 0x3u) << 2);
}

#if defined(__aarch64__)
inline uint32x4_t PackPxId4(uint32x4_t y, uint32x4_t c)
{
  const uint32x4_t m3fc = vdupq_n_u32(0x3FCu);
  const uint32x4_t m3 = vdupq_n_u32(0x3u);
  const uint32x4_t aff = vdupq_n_u32(0xFF000000u);
  const uint32x4_t yHi = vshlq_n_u32(vandq_u32(y, m3fc), 6);
  const uint32x4_t cHi = vshlq_n_u32(vandq_u32(c, m3fc), 14);
  const uint32x4_t yLo = vshlq_n_u32(vandq_u32(y, m3), 2);
  const uint32x4_t cLo = vshlq_n_u32(vandq_u32(c, m3), 6);
  return vorrq_u32(vorrq_u32(aff, vorrq_u32(cHi, yHi)), vorrq_u32(cLo, yLo));
}

inline uint32x4_t UnpackNv15Group(const uint8_t* p)
{
  const uint64_t v =
      static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(p)) |
      (static_cast<uint64_t>(p[4]) << 32);
  uint32_t vals[4];
  vals[0] = static_cast<uint32_t>(v & 0x3FFu);
  vals[1] = static_cast<uint32_t>((v >> 10) & 0x3FFu);
  vals[2] = static_cast<uint32_t>((v >> 20) & 0x3FFu);
  vals[3] = static_cast<uint32_t>((v >> 30) & 0x3FFu);
  return vld1q_u32(vals);
}
#endif

inline uint32_t UnpackY10(uint32_t px)
{
  return ((px >> 6) & 0x3FCu) | ((px >> 2) & 0x3u);
}

inline uint32_t UnpackC10(uint32_t px)
{
  return ((px >> 14) & 0x3FCu) | ((px >> 6) & 0x3u);
}

struct DvOsdLut
{
  float osdMaxLin = 0.0203f;
  float invOsdMaxLin = 1.0f / 0.0203f;
  std::array<float, 256> srgbToLin{};
  std::array<uint16_t, 4096> linToPq10{};
  std::array<uint16_t, 256> grayToY10{};
  std::array<uint16_t, 256> invAlpha{};

  DvOsdLut()
  {
    float nits = 203.0f;
    if (const char* env = std::getenv("KODI_HISTB_DV_OSD_NITS"))
    {
      const float v = std::strtof(env, nullptr);
      if (v >= 80.0f && v <= 1000.0f)
        nits = v;
    }
    osdMaxLin = nits / 10000.0f;
    invOsdMaxLin = 1.0f / osdMaxLin;

    constexpr double m1 = 2610.0 / 16384.0;
    constexpr double m2 = (2523.0 / 4096.0) * 128.0;
    constexpr double c1 = 3424.0 / 4096.0;
    constexpr double c2 = (2413.0 / 4096.0) * 32.0;
    constexpr double c3 = (2392.0 / 4096.0) * 32.0;

    for (int i = 0; i < 4096; ++i)
    {
      const double l = static_cast<double>(i) / 4095.0 * static_cast<double>(osdMaxLin);
      const double lm1 = std::pow(l, m1);
      const double pq = std::pow((c1 + c2 * lm1) / (1.0 + c3 * lm1), m2);
      linToPq10[i] = static_cast<uint16_t>(std::clamp(std::lround(pq * 1023.0), 0L, 1023L));
    }

    for (int i = 0; i < 256; ++i)
    {
      const double s = static_cast<double>(i) / 255.0;
      const double lin = (s <= 0.04045) ? (s / 12.92) : std::pow((s + 0.055) / 1.055, 2.4);
      srgbToLin[i] = static_cast<float>(lin * static_cast<double>(osdMaxLin));
      const int idx = std::clamp(static_cast<int>(std::lround(lin * 4095.0)), 0, 4095);
      const uint16_t pq = linToPq10[idx];
      grayToY10[i] = static_cast<uint16_t>(64 + ((static_cast<uint32_t>(pq) * 876u + 511u) / 1023u));
      invAlpha[i] = (i > 0) ? static_cast<uint16_t>((255u << 8) / static_cast<uint32_t>(i)) : 0;
    }
  }

  inline void ConvertArgb(uint32_t gpx,
                          bool neutralOnly,
                          uint32_t& aOut,
                          uint32_t& y10,
                          uint32_t& cb10,
                          uint32_t& cr10) const
  {
    const uint32_t a = gpx >> 24;
    aOut = a;
    if (a == 0)
      return;

    uint32_t r = (gpx >> 16) & 0xFFu;
    uint32_t g = (gpx >> 8) & 0xFFu;
    uint32_t b = gpx & 0xFFu;

    if (r == 0 && g == 0 && b == 0)
    {
      y10 = 64u;
      cb10 = 512u;
      cr10 = 512u;
      return;
    }

    if (a < 255u)
    {
      const uint32_t inv = invAlpha[a];
      r = std::min(255u, (r * inv + 128u) >> 8);
      g = std::min(255u, (g * inv + 128u) >> 8);
      b = std::min(255u, (b * inv + 128u) >> 8);
    }

    if (r == g && g == b)
    {
      y10 = grayToY10[r];
      cb10 = 512u;
      cr10 = 512u;
      return;
    }

    if (neutralOnly)
    {
      const uint32_t luma = (r * 54u + g * 183u + b * 19u + 128u) >> 8;
      y10 = grayToY10[std::min(255u, luma)];
      cb10 = 512u;
      cr10 = 512u;
      return;
    }

    const float rl = srgbToLin[r];
    const float gl = srgbToLin[g];
    const float bl = srgbToLin[b];

    const float r20 = 0.627404f * rl + 0.329283f * gl + 0.043313f * bl;
    const float g20 = 0.069097f * rl + 0.919540f * gl + 0.011362f * bl;
    const float b20 = 0.016391f * rl + 0.088013f * gl + 0.895595f * bl;

    const int ri = std::clamp(static_cast<int>(r20 * invOsdMaxLin * 4095.0f + 0.5f), 0, 4095);
    const int gi = std::clamp(static_cast<int>(g20 * invOsdMaxLin * 4095.0f + 0.5f), 0, 4095);
    const int bi = std::clamp(static_cast<int>(b20 * invOsdMaxLin * 4095.0f + 0.5f), 0, 4095);

    const float rp = static_cast<float>(linToPq10[ri]) * (1.0f / 1023.0f);
    const float gp = static_cast<float>(linToPq10[gi]) * (1.0f / 1023.0f);
    const float bp = static_cast<float>(linToPq10[bi]) * (1.0f / 1023.0f);

    const float yn = 0.2627f * rp + 0.6780f * gp + 0.0593f * bp;
    const float cb = (bp - yn) * (1.0f / 1.8814f);
    const float cr = (rp - yn) * (1.0f / 1.4746f);

    y10 = static_cast<uint32_t>(std::clamp(static_cast<int>(64.0f + yn * 876.0f + 0.5f), 64, 940));
    cb10 =
        static_cast<uint32_t>(std::clamp(static_cast<int>(512.0f + cb * 896.0f + 0.5f), 64, 960));
    cr10 =
        static_cast<uint32_t>(std::clamp(static_cast<int>(512.0f + cr * 896.0f + 0.5f), 64, 960));
  }
};

inline uint32_t BlendPx(uint32_t dstPx, uint32_t yUi, uint32_t cUi, uint32_t a)
{
  if (a >= 255u)
    return PackPxId(yUi, cUi);
  const uint32_t invA = 255u - a;
  const uint32_t yVid = UnpackY10(dstPx);
  const uint32_t cVid = UnpackC10(dstPx);
  const uint32_t yOut = ((yUi * a + yVid * invA) * 257u + 32768u) >> 16;
  const uint32_t cOut = ((cUi * a + cVid * invA) * 257u + 32768u) >> 16;
  return PackPxId(yOut, cOut);
}

inline uint32_t ReadNv15Sample(const uint8_t* row, uint32_t x)
{
  const uint32_t g = x >> 2;
  const uint32_t k = x & 3u;
  const uint8_t* p = row + g * 5u + k;
  const uint32_t w = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
  return (w >> (k * 2u)) & 0x3FFu;
}

void PatchMetadata3072(uint8_t* fb, uint32_t width, uint32_t pitch, const uint8_t pkt[128])
{
  uint32_t x = 0;
  uint32_t y = 0;
  auto* row = reinterpret_cast<uint32_t*>(fb);
  for (int i = 0; i < 3072; ++i)
  {
    const uint32_t px = row[x];
    const uint32_t b8 = px & 0xFFu;
    const uint32_t g8 = (px >> 8) & 0xFFu;
    const uint32_t r8 = (px >> 16) & 0xFFu;
    const uint32_t y12 = (g8 << 4) | (b8 & 0xFu);
    const uint32_t c12 = (r8 << 4) | (b8 >> 4);
    const int bitIdx = i & 1023;
    const uint32_t mdBit = (pkt[bitIdx >> 3] >> (7 - (bitIdx & 7))) & 1u;
    const uint32_t c0 = mdBit ^ static_cast<uint32_t>(__builtin_parity(c12 >> 1)) ^
                        static_cast<uint32_t>(__builtin_parity(y12));
    row[x] = (px & 0xFFFFFF00u) | ((b8 & 0xEFu) | (c0 << 4));
    if (++x == width)
    {
      x = 0;
      ++y;
      row = reinterpret_cast<uint32_t*>(fb + static_cast<size_t>(y) * pitch);
    }
  }
}

uint32_t VerifyMetadataInFb(const uint8_t* fb, uint32_t width, uint32_t pitch)
{
  uint8_t out[128] = {};
  uint32_t x = 0;
  uint32_t y = 0;
  const auto* row = reinterpret_cast<const uint32_t*>(fb);
  for (int i = 0; i < 1024; ++i)
  {
    const uint32_t px = row[x];
    const uint32_t b8 = px & 0xFFu;
    const uint32_t g8 = (px >> 8) & 0xFFu;
    const uint32_t r8 = (px >> 16) & 0xFFu;
    const uint32_t y12 = (g8 << 4) | (b8 & 0xFu);
    const uint32_t c12 = (r8 << 4) | (b8 >> 4);
    const uint32_t bit =
        (static_cast<uint32_t>(__builtin_parity(c12)) ^
         static_cast<uint32_t>(__builtin_parity(y12))) &
        1u;
    out[i >> 3] |= static_cast<uint8_t>(bit << (7 - (i & 7)));
    if (++x == width)
    {
      x = 0;
      ++y;
      row = reinterpret_cast<const uint32_t*>(fb + static_cast<size_t>(y) * pitch);
    }
  }
  return Mpeg2Crc32(out, 128);
}

inline void FillBlackRow(uint32_t* dst, uint32_t x0, uint32_t x1, uint32_t blkEven, uint32_t blkOdd)
{
  for (uint32_t x = x0; x < x1; ++x)
    dst[x] = (x & 1u) ? blkOdd : blkEven;
}

} // namespace

struct CVideoLayerBridgeDRMPRIME::DvTunnelState
{
  struct DumbBuf
  {
    uint32_t handle = 0;
    uint32_t pitch = 0;
    uint32_t fbId = 0;
    uint64_t size = 0;
    uint8_t* map = nullptr;
  };

  int drmFd = -1;
  uint32_t dstW = 0;
  uint32_t dstH = 0;
  std::array<DumbBuf, DV_NUM_BUFS> bufs{};
  int bufIdx = 0;
  uint32_t currentFbId = 0;

  bool hasMeta = false;
  bool useLut = false;
  bool loggedFrame0 = false;
  bool warnedUnsupportedFmt = false;
  bool warnedUnsupportedGui = false;
  bool loggedGuiComposite = false;
  bool cbRegistered = false;
  uint8_t ccmPkt[128] = {};
  uint32_t lutY[1024] = {};
  uint32_t lutCb[1024] = {};
  uint32_t lutCr[1024] = {};

  DvOsdLut osdLut;
  std::mutex stateMtx;

  std::vector<uint32_t> guiPixels;
  std::vector<uint32_t> guiConv;
  std::vector<uint8_t> guiRowDirty;
  bool guiConvUseLut = false;
  bool guiResized = false;
  bool guiLutChanged = false;
  const uint8_t* guiMapBase = nullptr;
  uint32_t guiMapStride = 0;
  std::chrono::steady_clock::time_point lastGuiReadTime{};
  uint32_t guiW = 0;
  uint32_t guiH = 0;
  bool hasGui = false;
  CVideoBufferDRMPRIME* lastBuffer = nullptr;
  CRect lastDestRect;
  std::chrono::steady_clock::time_point lastVideoTime{};

  const uint8_t* yBase = nullptr;
  const uint8_t* uvBase = nullptr;
  uint8_t* dstBase = nullptr;
  uint32_t srcW = 0;
  uint32_t srcH = 0;
  uint32_t yPitch = 0;
  uint32_t uvPitch = 0;
  uint32_t dstPitch = 0;
  uint32_t rectX0 = 0;
  uint32_t rectY0 = 0;
  uint32_t rectW = 0;
  uint32_t rectH = 0;
  uint32_t blkEven = 0;
  uint32_t blkOdd = 0;
  int workerMode = 0; // 0 = pack video, 1 = scan + convert GUI
  bool blendGuiAfterPack = false;
  bool metaPatchedInPack = false;

  mutable std::atomic<uint32_t> nextRow{0};

  inline uint32_t EncodeGuiConv(uint32_t gpx, bool neutralOnly) const
  {
    if ((gpx >> 24) == 0)
      return 0;
    uint32_t aOut = 0, yUi = 0, cbUi = 0, crUi = 0;
    osdLut.ConvertArgb(gpx, neutralOnly, aOut, yUi, cbUi, crUi);
    const uint32_t y8 = std::min(255u, (yUi + 2u) >> 2);
    const uint32_t cb8 = std::min(255u, (cbUi + 2u) >> 2);
    const uint32_t cr8 = std::min(255u, (crUi + 2u) >> 2);
    return (aOut << 24) | (y8 << 16) | (cb8 << 8) | cr8;
  }

  static inline uint32_t BlendConv(uint32_t dstPx, uint32_t conv, bool odd)
  {
    const uint32_t a = conv >> 24;
    const uint32_t yUi = ((conv >> 16) & 0xFFu) << 2;
    const uint32_t cUi = (odd ? (conv & 0xFFu) : ((conv >> 8) & 0xFFu)) << 2;
    return BlendPx(dstPx, yUi, cUi, a);
  }

  void ReconvertGuiConv(bool neutralOnly)
  {
    if (guiW == 0 || guiH == 0 || guiPixels.size() < static_cast<size_t>(guiW) * guiH)
      return;
    guiConv.resize(static_cast<size_t>(guiW) * guiH);
    for (uint32_t y = 0; y < guiH; ++y)
    {
      if (!guiRowDirty[y])
        continue;
      const uint32_t* src = guiPixels.data() + static_cast<size_t>(y) * guiW;
      uint32_t* dst = guiConv.data() + static_cast<size_t>(y) * guiW;
      uint32_t lastGpx = 0;
      uint32_t lastConv = 0;
      for (uint32_t x = 0; x < guiW; ++x)
      {
        const uint32_t gpx = src[x];
        if (gpx == lastGpx)
          dst[x] = lastConv;
        else
        {
          lastGpx = gpx;
          lastConv = EncodeGuiConv(gpx, neutralOnly);
          dst[x] = lastConv;
        }
      }
    }
    guiConvUseLut = neutralOnly;
  }

  std::array<std::thread, DV_NUM_WORKERS - 1> workers;
  std::mutex mtx;
  std::condition_variable cvStart;
  std::condition_variable cvDone;
  int gen = 0;
  int remaining = 0;
  bool quit = false;
  bool poolStarted = false;

  explicit DvTunnelState(int fd) : drmFd(fd) {}

  ~DvTunnelState()
  {
    StopPool();
    FreeBuffers();
  }

  void StartPool()
  {
    if (poolStarted)
      return;
    quit = false;
    for (int i = 0; i < DV_NUM_WORKERS - 1; ++i)
      workers[i] = std::thread([this, i]() { WorkerLoop(i); });
    poolStarted = true;
  }

  void StopPool()
  {
    if (!poolStarted)
      return;
    {
      std::lock_guard<std::mutex> lk(mtx);
      quit = true;
    }
    cvStart.notify_all();
    for (auto& t : workers)
    {
      if (t.joinable())
        t.join();
    }
    poolStarted = false;
  }

  void FreeBuffers()
  {
    for (auto& b : bufs)
    {
      if (b.fbId)
      {
        drmModeRmFB(drmFd, b.fbId);
        b.fbId = 0;
      }
      if (b.map && b.map != MAP_FAILED)
      {
        munmap(b.map, b.size);
        b.map = nullptr;
      }
      if (b.handle)
      {
        struct drm_mode_destroy_dumb dd = {};
        dd.handle = b.handle;
        ioctl(drmFd, DRM_IOCTL_MODE_DESTROY_DUMB, &dd);
        b.handle = 0;
      }
      b.pitch = 0;
      b.size = 0;
    }
    dstW = 0;
    dstH = 0;
    bufIdx = 0;
    currentFbId = 0;
  }

  bool EnsureBuffers(uint32_t w, uint32_t h)
  {
    if (dstW == w && dstH == h && bufs[0].fbId != 0)
      return true;

    FreeBuffers();
    if (w < 64 || h < 64 || (w & 1u) || (h & 1u))
      return false;

    for (auto& b : bufs)
    {
      struct drm_mode_create_dumb cd = {};
      cd.width = w;
      cd.height = h;
      cd.bpp = 32;
      if (ioctl(drmFd, DRM_IOCTL_MODE_CREATE_DUMB, &cd) < 0)
      {
        CLog::Log(LOGERROR, "CVideoLayerBridgeDRMPRIME: DV CREATE_DUMB {}x{} failed: {}", w, h,
                  strerror(errno));
        FreeBuffers();
        return false;
      }
      b.handle = cd.handle;
      b.pitch = cd.pitch;
      b.size = cd.size;

      struct drm_mode_map_dumb md = {};
      md.handle = cd.handle;
      if (ioctl(drmFd, DRM_IOCTL_MODE_MAP_DUMB, &md) < 0)
      {
        CLog::Log(LOGERROR, "CVideoLayerBridgeDRMPRIME: DV MAP_DUMB failed: {}", strerror(errno));
        FreeBuffers();
        return false;
      }
      b.map = static_cast<uint8_t*>(
          mmap(nullptr, b.size, PROT_READ | PROT_WRITE, MAP_SHARED, drmFd, md.offset));
      if (b.map == MAP_FAILED)
      {
        b.map = nullptr;
        CLog::Log(LOGERROR, "CVideoLayerBridgeDRMPRIME: DV mmap failed: {}", strerror(errno));
        FreeBuffers();
        return false;
      }

      uint32_t handles[4] = {b.handle, 0, 0, 0};
      uint32_t pitches[4] = {b.pitch, 0, 0, 0};
      uint32_t offsets[4] = {0, 0, 0, 0};
      if (drmModeAddFB2(drmFd, w, h, DRM_FORMAT_XRGB8888, handles, pitches, offsets, &b.fbId, 0) !=
          0)
      {
        CLog::Log(LOGERROR, "CVideoLayerBridgeDRMPRIME: DV drmModeAddFB2 failed: {}",
                  strerror(errno));
        FreeBuffers();
        return false;
      }
    }

    dstW = w;
    dstH = h;
    bufIdx = 0;
    StartPool();
    return true;
  }

  void PackSlice(int, bool doBlend) const
  {
    const bool fast1to1 =
        (rectX0 == 0 && rectW == dstW && srcW == dstW && rectH == srcH && (rectY0 & 1u) == 0 &&
         (srcW & 3u) == 0 && (srcH & 1u) == 0);
    const bool blend2x2 = doBlend && hasGui && (dstW == guiW * 2u) && (dstH == guiH * 2u);
    constexpr uint32_t CHUNK_ROWS = 32u;

    for (;;)
    {
      const uint32_t y0 = nextRow.fetch_add(CHUNK_ROWS, std::memory_order_relaxed);
      if (y0 >= dstH)
        break;
      const uint32_t y1 = std::min(y0 + CHUNK_ROWS, dstH);

    if (fast1to1)
    {
      const uint32_t groups = srcW / 4u;
      const uint32_t actY0 = rectY0;
      const uint32_t actY1 = rectY0 + rectH;

      for (uint32_t dy = y0; dy < y1; dy += 2)
      {
        auto* d0 = reinterpret_cast<uint32_t*>(dstBase + static_cast<size_t>(dy) * dstPitch);
        auto* d1 = reinterpret_cast<uint32_t*>(dstBase + static_cast<size_t>(dy + 1) * dstPitch);
        const bool rowDirty = blend2x2 && guiRowDirty[dy >> 1];
        const bool patchMetaRow0 = (dy == 0 && metaPatchedInPack);
        thread_local std::vector<uint32_t> row0Buf;
        uint32_t* w0 = d0;
        if (patchMetaRow0)
        {
          if (row0Buf.size() < dstW)
            row0Buf.resize(dstW);
          w0 = row0Buf.data();
        }

        if (dy < actY0 || dy >= actY1)
        {
          if (!rowDirty)
          {
            FillBlackRow(w0, 0, dstW, blkEven, blkOdd);
            FillBlackRow(d1, 0, dstW, blkEven, blkOdd);
          }
          else
          {
            const uint32_t* grow = guiConv.data() + static_cast<size_t>(dy >> 1) * guiW;
            for (uint32_t gx = 0; gx < guiW; ++gx)
            {
              const uint32_t dx = gx << 1;
              const uint32_t gc = grow[gx];
              if (gc == 0)
              {
                w0[dx] = blkEven;
                w0[dx + 1] = blkOdd;
                d1[dx] = blkEven;
                d1[dx + 1] = blkOdd;
              }
              else
              {
                const uint32_t pE = BlendConv(blkEven, gc, false);
                const uint32_t pO = BlendConv(blkOdd, gc, true);
                w0[dx] = pE;
                w0[dx + 1] = pO;
                d1[dx] = pE;
                d1[dx + 1] = pO;
              }
            }
          }
          if (patchMetaRow0)
          {
            PatchMetadata3072(reinterpret_cast<uint8_t*>(w0), dstW, dstW * 4u, ccmPkt);
            std::memcpy(d0, w0, static_cast<size_t>(dstW) * 4u);
          }
          continue;
        }

        const uint32_t sy = dy - actY0;
        const uint8_t* yp0 = yBase + static_cast<size_t>(sy) * yPitch;
        const uint8_t* yp1 = yp0 + yPitch;
        const uint8_t* cp = uvBase + static_cast<size_t>(sy >> 1) * uvPitch;

        uint32_t* o0 = w0;
        uint32_t* o1 = d1;

        if (!useLut)
        {
          if (!rowDirty)
          {
#if defined(__aarch64__)
            for (uint32_t g = 0; g < groups; ++g, yp0 += 5, yp1 += 5, cp += 5, o0 += 4, o1 += 4)
            {
              if ((g & 15u) == 0)
              {
                __builtin_prefetch(yp0 + 160, 0, 0);
                __builtin_prefetch(yp1 + 160, 0, 0);
                __builtin_prefetch(cp + 160, 0, 0);
              }
              const uint64_t cv =
                  static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(cp)) |
                  (static_cast<uint64_t>(cp[4]) << 32);
              const uint64_t yv0 =
                  static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(yp0)) |
                  (static_cast<uint64_t>(yp0[4]) << 32);
              const uint64_t yv1 =
                  static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(yp1)) |
                  (static_cast<uint64_t>(yp1[4]) << 32);
              const uint32x4_t c = {static_cast<uint32_t>(cv & 0x3FFu),
                                    static_cast<uint32_t>((cv >> 10) & 0x3FFu),
                                    static_cast<uint32_t>((cv >> 20) & 0x3FFu),
                                    static_cast<uint32_t>((cv >> 30) & 0x3FFu)};
              const uint32x4_t yv0v = {static_cast<uint32_t>(yv0 & 0x3FFu),
                                       static_cast<uint32_t>((yv0 >> 10) & 0x3FFu),
                                       static_cast<uint32_t>((yv0 >> 20) & 0x3FFu),
                                       static_cast<uint32_t>((yv0 >> 30) & 0x3FFu)};
              const uint32x4_t yv1v = {static_cast<uint32_t>(yv1 & 0x3FFu),
                                       static_cast<uint32_t>((yv1 >> 10) & 0x3FFu),
                                       static_cast<uint32_t>((yv1 >> 20) & 0x3FFu),
                                       static_cast<uint32_t>((yv1 >> 30) & 0x3FFu)};
              vst1q_u32(o0, PackPxId4(yv0v, c));
              vst1q_u32(o1, PackPxId4(yv1v, c));
            }
#else
            for (uint32_t g = 0; g < groups; ++g, yp0 += 5, yp1 += 5, cp += 5, o0 += 4, o1 += 4)
            {
              const uint64_t cv =
                  *reinterpret_cast<const uint32_t*>(cp) | (static_cast<uint64_t>(cp[4]) << 32);
              const uint64_t yv0 =
                  *reinterpret_cast<const uint32_t*>(yp0) | (static_cast<uint64_t>(yp0[4]) << 32);
              const uint64_t yv1 =
                  *reinterpret_cast<const uint32_t*>(yp1) | (static_cast<uint64_t>(yp1[4]) << 32);
              const uint32_t c0 = cv & 0x3FFu;
              const uint32_t c1 = (cv >> 10) & 0x3FFu;
              const uint32_t c2 = (cv >> 20) & 0x3FFu;
              const uint32_t c3 = (cv >> 30) & 0x3FFu;
              o0[0] = PackPxId(yv0 & 0x3FFu, c0);
              o0[1] = PackPxId((yv0 >> 10) & 0x3FFu, c1);
              o0[2] = PackPxId((yv0 >> 20) & 0x3FFu, c2);
              o0[3] = PackPxId((yv0 >> 30) & 0x3FFu, c3);
              o1[0] = PackPxId(yv1 & 0x3FFu, c0);
              o1[1] = PackPxId((yv1 >> 10) & 0x3FFu, c1);
              o1[2] = PackPxId((yv1 >> 20) & 0x3FFu, c2);
              o1[3] = PackPxId((yv1 >> 30) & 0x3FFu, c3);
            }
#endif
          }
          else
          {
            const uint32_t* grow = guiConv.data() + static_cast<size_t>(dy >> 1) * guiW;
            for (uint32_t g = 0; g < groups;
                 ++g, yp0 += 5, yp1 += 5, cp += 5, o0 += 4, o1 += 4, grow += 2)
            {
              const uint32_t gc0 = grow[0];
              const uint32_t gc1 = grow[1];
#if defined(__aarch64__)
              if ((g & 15u) == 0)
              {
                __builtin_prefetch(yp0 + 160, 0, 0);
                __builtin_prefetch(yp1 + 160, 0, 0);
                __builtin_prefetch(cp + 160, 0, 0);
              }
              if (((gc0 & gc1) >> 24) == 0xFFu)
              {
                const uint32x4_t yUi = {((gc0 >> 16) & 0xFFu) << 2, ((gc0 >> 16) & 0xFFu) << 2,
                                        ((gc1 >> 16) & 0xFFu) << 2, ((gc1 >> 16) & 0xFFu) << 2};
                const uint32x4_t cUi = {((gc0 >> 8) & 0xFFu) << 2, (gc0 & 0xFFu) << 2,
                                        ((gc1 >> 8) & 0xFFu) << 2, (gc1 & 0xFFu) << 2};
                const uint32x4_t out = PackPxId4(yUi, cUi);
                vst1q_u32(o0, out);
                vst1q_u32(o1, out);
                continue;
              }
              const uint64_t cv =
                  static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(cp)) |
                  (static_cast<uint64_t>(cp[4]) << 32);
              const uint64_t yv0 =
                  static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(yp0)) |
                  (static_cast<uint64_t>(yp0[4]) << 32);
              const uint64_t yv1 =
                  static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(yp1)) |
                  (static_cast<uint64_t>(yp1[4]) << 32);
              const uint32x4_t c = {static_cast<uint32_t>(cv & 0x3FFu),
                                    static_cast<uint32_t>((cv >> 10) & 0x3FFu),
                                    static_cast<uint32_t>((cv >> 20) & 0x3FFu),
                                    static_cast<uint32_t>((cv >> 30) & 0x3FFu)};
              const uint32x4_t yv0v = {static_cast<uint32_t>(yv0 & 0x3FFu),
                                       static_cast<uint32_t>((yv0 >> 10) & 0x3FFu),
                                       static_cast<uint32_t>((yv0 >> 20) & 0x3FFu),
                                       static_cast<uint32_t>((yv0 >> 30) & 0x3FFu)};
              const uint32x4_t yv1v = {static_cast<uint32_t>(yv1 & 0x3FFu),
                                       static_cast<uint32_t>((yv1 >> 10) & 0x3FFu),
                                       static_cast<uint32_t>((yv1 >> 20) & 0x3FFu),
                                       static_cast<uint32_t>((yv1 >> 30) & 0x3FFu)};
              if ((gc0 | gc1) == 0)
              {
                vst1q_u32(o0, PackPxId4(yv0v, c));
                vst1q_u32(o1, PackPxId4(yv1v, c));
                continue;
              }
              const uint32_t a0 = gc0 >> 24;
              const uint32_t a1 = gc1 >> 24;
              const uint16_t ae0 = static_cast<uint16_t>(a0 + (a0 >> 7));
              const uint16_t ae1 = static_cast<uint16_t>(a1 + (a1 >> 7));
              const uint16x4_t aV = {ae0, ae0, ae1, ae1};
              const uint16x4_t invV = vsub_u16(vdup_n_u16(256u), aV);
              const uint16x4_t yUi = {static_cast<uint16_t>((gc0 >> 16) & 0xFFu),
                                      static_cast<uint16_t>((gc0 >> 16) & 0xFFu),
                                      static_cast<uint16_t>((gc1 >> 16) & 0xFFu),
                                      static_cast<uint16_t>((gc1 >> 16) & 0xFFu)};
              const uint16x4_t cUi = {static_cast<uint16_t>((gc0 >> 8) & 0xFFu),
                                      static_cast<uint16_t>(gc0 & 0xFFu),
                                      static_cast<uint16_t>((gc1 >> 8) & 0xFFu),
                                      static_cast<uint16_t>(gc1 & 0xFFu)};
              const uint16x4_t yUiA = vmul_u16(yUi, aV);
              const uint16x4_t cUiA = vmul_u16(cUi, aV);
              const uint16x4_t c8 = vqmovn_u32(vshrq_n_u32(c, 2));
              const uint16x4_t y08 = vqmovn_u32(vshrq_n_u32(yv0v, 2));
              const uint16x4_t y18 = vqmovn_u32(vshrq_n_u32(yv1v, 2));
              const uint32x4_t cOut = vmovl_u16(vshr_n_u16(vmla_u16(cUiA, c8, invV), 6));
              const uint32x4_t y0Out = vmovl_u16(vshr_n_u16(vmla_u16(yUiA, y08, invV), 6));
              const uint32x4_t y1Out = vmovl_u16(vshr_n_u16(vmla_u16(yUiA, y18, invV), 6));
              vst1q_u32(o0, PackPxId4(y0Out, cOut));
              vst1q_u32(o1, PackPxId4(y1Out, cOut));
#else
              const uint64_t cv =
                  *reinterpret_cast<const uint32_t*>(cp) | (static_cast<uint64_t>(cp[4]) << 32);
              const uint64_t yv0 =
                  *reinterpret_cast<const uint32_t*>(yp0) | (static_cast<uint64_t>(yp0[4]) << 32);
              const uint64_t yv1 =
                  *reinterpret_cast<const uint32_t*>(yp1) | (static_cast<uint64_t>(yp1[4]) << 32);
              const uint32_t c0 = cv & 0x3FFu;
              const uint32_t c1 = (cv >> 10) & 0x3FFu;
              const uint32_t c2 = (cv >> 20) & 0x3FFu;
              const uint32_t c3 = (cv >> 30) & 0x3FFu;
              uint32_t p00 = PackPxId(yv0 & 0x3FFu, c0);
              uint32_t p01 = PackPxId((yv0 >> 10) & 0x3FFu, c1);
              uint32_t p02 = PackPxId((yv0 >> 20) & 0x3FFu, c2);
              uint32_t p03 = PackPxId((yv0 >> 30) & 0x3FFu, c3);
              uint32_t p10 = PackPxId(yv1 & 0x3FFu, c0);
              uint32_t p11 = PackPxId((yv1 >> 10) & 0x3FFu, c1);
              uint32_t p12 = PackPxId((yv1 >> 20) & 0x3FFu, c2);
              uint32_t p13 = PackPxId((yv1 >> 30) & 0x3FFu, c3);
              if (gc0)
              {
                p00 = BlendConv(p00, gc0, false);
                p01 = BlendConv(p01, gc0, true);
                p10 = BlendConv(p10, gc0, false);
                p11 = BlendConv(p11, gc0, true);
              }
              if (gc1)
              {
                p02 = BlendConv(p02, gc1, false);
                p03 = BlendConv(p03, gc1, true);
                p12 = BlendConv(p12, gc1, false);
                p13 = BlendConv(p13, gc1, true);
              }
              o0[0] = p00;
              o0[1] = p01;
              o0[2] = p02;
              o0[3] = p03;
              o1[0] = p10;
              o1[1] = p11;
              o1[2] = p12;
              o1[3] = p13;
#endif
            }
          }
        }
        else
        {
          if (!rowDirty)
          {
            for (uint32_t g = 0; g < groups; ++g, yp0 += 5, yp1 += 5, cp += 5, o0 += 4, o1 += 4)
            {
              const uint64_t cv =
                  *reinterpret_cast<const uint32_t*>(cp) | (static_cast<uint64_t>(cp[4]) << 32);
              const uint64_t yv0 =
                  *reinterpret_cast<const uint32_t*>(yp0) | (static_cast<uint64_t>(yp0[4]) << 32);
              const uint64_t yv1 =
                  *reinterpret_cast<const uint32_t*>(yp1) | (static_cast<uint64_t>(yp1[4]) << 32);
              const uint32_t c0 = lutCb[cv & 0x3FFu];
              const uint32_t c1 = lutCr[(cv >> 10) & 0x3FFu];
              const uint32_t c2 = lutCb[(cv >> 20) & 0x3FFu];
              const uint32_t c3 = lutCr[(cv >> 30) & 0x3FFu];
              o0[0] = lutY[yv0 & 0x3FFu] | c0;
              o0[1] = lutY[(yv0 >> 10) & 0x3FFu] | c1;
              o0[2] = lutY[(yv0 >> 20) & 0x3FFu] | c2;
              o0[3] = lutY[(yv0 >> 30) & 0x3FFu] | c3;
              o1[0] = lutY[yv1 & 0x3FFu] | c0;
              o1[1] = lutY[(yv1 >> 10) & 0x3FFu] | c1;
              o1[2] = lutY[(yv1 >> 20) & 0x3FFu] | c2;
              o1[3] = lutY[(yv1 >> 30) & 0x3FFu] | c3;
            }
          }
          else
          {
            const uint32_t* grow = guiConv.data() + static_cast<size_t>(dy >> 1) * guiW;
            for (uint32_t g = 0; g < groups;
                 ++g, yp0 += 5, yp1 += 5, cp += 5, o0 += 4, o1 += 4, grow += 2)
            {
              const uint32_t gc0 = grow[0];
              const uint32_t gc1 = grow[1];
              const uint64_t cv =
                  *reinterpret_cast<const uint32_t*>(cp) | (static_cast<uint64_t>(cp[4]) << 32);
              const uint64_t yv0 =
                  *reinterpret_cast<const uint32_t*>(yp0) | (static_cast<uint64_t>(yp0[4]) << 32);
              const uint64_t yv1 =
                  *reinterpret_cast<const uint32_t*>(yp1) | (static_cast<uint64_t>(yp1[4]) << 32);
              const uint32_t c0 = lutCb[cv & 0x3FFu];
              const uint32_t c1 = lutCr[(cv >> 10) & 0x3FFu];
              const uint32_t c2 = lutCb[(cv >> 20) & 0x3FFu];
              const uint32_t c3 = lutCr[(cv >> 30) & 0x3FFu];
              uint32_t p00 = lutY[yv0 & 0x3FFu] | c0;
              uint32_t p01 = lutY[(yv0 >> 10) & 0x3FFu] | c1;
              uint32_t p02 = lutY[(yv0 >> 20) & 0x3FFu] | c2;
              uint32_t p03 = lutY[(yv0 >> 30) & 0x3FFu] | c3;
              uint32_t p10 = lutY[yv1 & 0x3FFu] | c0;
              uint32_t p11 = lutY[(yv1 >> 10) & 0x3FFu] | c1;
              uint32_t p12 = lutY[(yv1 >> 20) & 0x3FFu] | c2;
              uint32_t p13 = lutY[(yv1 >> 30) & 0x3FFu] | c3;
              if (gc0)
              {
                p00 = BlendConv(p00, gc0, false);
                p01 = BlendConv(p01, gc0, true);
                p10 = BlendConv(p10, gc0, false);
                p11 = BlendConv(p11, gc0, true);
              }
              if (gc1)
              {
                p02 = BlendConv(p02, gc1, false);
                p03 = BlendConv(p03, gc1, true);
                p12 = BlendConv(p12, gc1, false);
                p13 = BlendConv(p13, gc1, true);
              }
              o0[0] = p00;
              o0[1] = p01;
              o0[2] = p02;
              o0[3] = p03;
              o1[0] = p10;
              o1[1] = p11;
              o1[2] = p12;
              o1[3] = p13;
            }
          }
        }
        if (patchMetaRow0)
        {
          PatchMetadata3072(reinterpret_cast<uint8_t*>(w0), dstW, dstW * 4u, ccmPkt);
          std::memcpy(d0, w0, static_cast<size_t>(dstW) * 4u);
        }
      }
      continue;
    }

    const uint32_t rx0 = rectX0;
    const uint32_t rx1 = rectX0 + rectW;
    const uint32_t ry0 = rectY0;
    const uint32_t ry1 = rectY0 + rectH;

    for (uint32_t dy = y0; dy < y1; ++dy)
    {
      auto* dst = reinterpret_cast<uint32_t*>(dstBase + static_cast<size_t>(dy) * dstPitch);
      const bool rowBlend = doBlend && hasGui && guiW > 0 && guiH > 0;
      const uint32_t gy =
          rowBlend ? static_cast<uint32_t>((static_cast<uint64_t>(dy) * guiH) / dstH) : 0u;
      const bool rowDirty = rowBlend && guiRowDirty[gy];
      const uint32_t* grow =
          rowDirty ? (guiPixels.data() + static_cast<size_t>(gy) * guiW) : nullptr;

      if (dy < ry0 || dy >= ry1 || rectW == 0 || rectH == 0)
      {
        if (!rowDirty)
        {
          FillBlackRow(dst, 0, dstW, blkEven, blkOdd);
        }
        else
        {
          for (uint32_t dx = 0; dx < dstW; ++dx)
          {
            uint32_t px = (dx & 1u) ? blkOdd : blkEven;
            const uint32_t gx = static_cast<uint32_t>((static_cast<uint64_t>(dx) * guiW) / dstW);
            const uint32_t gpx = grow[gx];
            if (gpx >> 24)
            {
              uint32_t aOut = 0, yUi = 0, cbUi = 0, crUi = 0;
              osdLut.ConvertArgb(gpx, useLut, aOut, yUi, cbUi, crUi);
              px = BlendPx(px, yUi, (dx & 1u) ? crUi : cbUi, aOut);
            }
            dst[dx] = px;
          }
        }
        continue;
      }

      if (!rowDirty)
      {
        if (rx0 > 0)
          FillBlackRow(dst, 0, rx0, blkEven, blkOdd);
        if (rx1 < dstW)
          FillBlackRow(dst, rx1, dstW, blkEven, blkOdd);
      }
      else
      {
        for (uint32_t dx = 0; dx < rx0; ++dx)
        {
          uint32_t px = (dx & 1u) ? blkOdd : blkEven;
          const uint32_t gx = static_cast<uint32_t>((static_cast<uint64_t>(dx) * guiW) / dstW);
          if (grow[gx] >> 24)
          {
            uint32_t aOut = 0, yUi = 0, cbUi = 0, crUi = 0;
            osdLut.ConvertArgb(grow[gx], useLut, aOut, yUi, cbUi, crUi);
            px = BlendPx(px, yUi, (dx & 1u) ? crUi : cbUi, aOut);
          }
          dst[dx] = px;
        }
        for (uint32_t dx = rx1; dx < dstW; ++dx)
        {
          uint32_t px = (dx & 1u) ? blkOdd : blkEven;
          const uint32_t gx = static_cast<uint32_t>((static_cast<uint64_t>(dx) * guiW) / dstW);
          if (grow[gx] >> 24)
          {
            uint32_t aOut = 0, yUi = 0, cbUi = 0, crUi = 0;
            osdLut.ConvertArgb(grow[gx], useLut, aOut, yUi, cbUi, crUi);
            px = BlendPx(px, yUi, (dx & 1u) ? crUi : cbUi, aOut);
          }
          dst[dx] = px;
        }
      }

      const uint32_t sy = static_cast<uint32_t>((static_cast<uint64_t>(dy - ry0) * srcH) / rectH);
      const uint8_t* yRow = yBase + static_cast<size_t>(sy) * yPitch;
      const uint8_t* uvRow = uvBase + static_cast<size_t>(sy >> 1) * uvPitch;

      for (uint32_t dx = rx0; dx < rx1; ++dx)
      {
        const uint32_t sx =
            static_cast<uint32_t>((static_cast<uint64_t>(dx - rx0) * srcW) / rectW);
        const uint32_t y10 = ReadNv15Sample(yRow, sx);
        const uint32_t csx = (sx & ~1u) | (dx & 1u);
        const uint32_t c10 = ReadNv15Sample(uvRow, csx);
        uint32_t px = !useLut ? PackPxId(y10, c10) : (lutY[y10] | ((dx & 1u) ? lutCr[c10] : lutCb[c10]));
        if (rowDirty)
        {
          const uint32_t gx = static_cast<uint32_t>((static_cast<uint64_t>(dx) * guiW) / dstW);
          const uint32_t gpx = grow[gx];
          if (gpx >> 24)
          {
            uint32_t aOut = 0, yUi = 0, cbUi = 0, crUi = 0;
            osdLut.ConvertArgb(gpx, useLut, aOut, yUi, cbUi, crUi);
            px = BlendPx(px, yUi, (dx & 1u) ? crUi : cbUi, aOut);
          }
        }
        dst[dx] = px;
      }
    }
    }
  }

  void ScanAndConvertGuiSlice(int)
  {
    const size_t rowBytes = static_cast<size_t>(guiW) * 4u;
    constexpr uint32_t CHUNK_ROWS = 16u;

    for (;;)
    {
      const uint32_t y0 = nextRow.fetch_add(CHUNK_ROWS, std::memory_order_relaxed);
      if (y0 >= guiH)
        break;
      const uint32_t y1 = std::min(y0 + CHUNK_ROWS, guiH);

      for (uint32_t y = y0; y < y1; ++y)
      {
        const auto* srcRow =
            reinterpret_cast<const uint32_t*>(guiMapBase + static_cast<size_t>(y) * guiMapStride);
        uint32_t alphaOr = 0;
#if defined(__aarch64__)
        uint32x4_t acc = vdupq_n_u32(0);
        const uint32x4_t aMask = vdupq_n_u32(0xFF000000u);
        uint32_t x = 0;
        for (; x + 16 <= guiW; x += 16)
        {
          const uint32x4_t v0 = vld1q_u32(srcRow + x);
          const uint32x4_t v1 = vld1q_u32(srcRow + x + 4);
          const uint32x4_t v2 = vld1q_u32(srcRow + x + 8);
          const uint32x4_t v3 = vld1q_u32(srcRow + x + 12);
          acc = vorrq_u32(acc, vandq_u32(vorrq_u32(vorrq_u32(v0, v1), vorrq_u32(v2, v3)), aMask));
        }
        for (; x < guiW; ++x)
          alphaOr |= (srcRow[x] & 0xFF000000u);
        alphaOr |= vgetq_lane_u32(acc, 0) | vgetq_lane_u32(acc, 1) | vgetq_lane_u32(acc, 2) |
                   vgetq_lane_u32(acc, 3);
#else
        for (uint32_t x = 0; x < guiW; ++x)
          alphaOr |= (srcRow[x] & 0xFF000000u);
#endif
        if (!alphaOr)
        {
          guiRowDirty[y] = 0;
          continue;
        }

        uint32_t* dstRow = guiPixels.data() + static_cast<size_t>(y) * guiW;
        uint32_t* convRow = guiConv.data() + static_cast<size_t>(y) * guiW;
        thread_local std::vector<uint32_t> rowBuf;
        if (rowBuf.size() < guiW)
          rowBuf.resize(guiW);
        std::memcpy(rowBuf.data(), srcRow, rowBytes);
        const bool rowSame =
            !guiResized && !guiLutChanged && guiRowDirty[y] &&
            (std::memcmp(dstRow, rowBuf.data(), rowBytes) == 0);
        if (!rowSame)
        {
          std::memcpy(dstRow, rowBuf.data(), rowBytes);
          uint32_t lastGpx = 0;
          uint32_t lastConv = 0;
          for (uint32_t x = 0; x < guiW; ++x)
          {
            const uint32_t gpx = rowBuf[x];
            if (gpx == lastGpx)
            {
              convRow[x] = lastConv;
            }
            else
            {
              lastGpx = gpx;
              lastConv = EncodeGuiConv(gpx, useLut);
              convRow[x] = lastConv;
            }
          }
        }
        guiRowDirty[y] = 1;
      }
    }
  }

  void WorkerLoop(int tid)
  {
    int myGen = 0;
    for (;;)
    {
      std::unique_lock<std::mutex> lk(mtx);
      cvStart.wait(lk, [this, myGen]() { return gen != myGen || quit; });
      if (quit)
        break;
      myGen = gen;
      const int mode = workerMode;
      const bool doBlend = blendGuiAfterPack;
      lk.unlock();

      if (mode == 0)
        PackSlice(tid, doBlend);
      else
        ScanAndConvertGuiSlice(tid);

      lk.lock();
      if (--remaining == 0)
        cvDone.notify_one();
    }
  }

  void RunWorkers(int mode, bool doBlend)
  {
    nextRow.store(0, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(mtx);
      workerMode = mode;
      blendGuiAfterPack = doBlend;
      remaining = DV_NUM_WORKERS - 1;
      ++gen;
    }
    cvStart.notify_all();

    if (mode == 0)
      PackSlice(DV_NUM_WORKERS - 1, doBlend);
    else
      ScanAndConvertGuiSlice(DV_NUM_WORKERS - 1);

    std::unique_lock<std::mutex> lk(mtx);
    cvDone.wait(lk, [this]() { return remaining == 0; });
  }

  void RunPack(bool doBlend) { RunWorkers(0, doBlend); }
};

CVideoLayerBridgeDRMPRIME::CVideoLayerBridgeDRMPRIME(std::shared_ptr<CDRMAtomic> drm)
  : m_DRM(std::move(drm))
{
}

CVideoLayerBridgeDRMPRIME::~CVideoLayerBridgeDRMPRIME()
{
  DestroyDvTunnel();

  Release(m_prev_buffer);
  Release(m_buffer);

  // the plane-off commit from Disable has run by now, so these are plain frees
  for (uint32_t fbId : m_fbCache.TakeAll())
    drmModeRmFB(m_DRM->GetFileDescriptor(), fbId);
}

void CVideoLayerBridgeDRMPRIME::DestroyDvTunnel()
{
  if (m_DRM)
  {
    m_DRM->SetDvGuiCallback(nullptr);
    m_DRM->SetDvTunnelFb(0);
  }
  if (m_dvTunnel && m_dvTunnel->lastBuffer)
  {
    Release(m_dvTunnel->lastBuffer);
    m_dvTunnel->lastBuffer = nullptr;
  }
  m_dvTunnel.reset();
}

void CVideoLayerBridgeDRMPRIME::Disable()
{
  if (m_DRM)
  {
    m_DRM->SetDvGuiCallback(nullptr);
    m_DRM->SetDvTunnelFb(0);
  }
  if (m_dvTunnel && m_dvTunnel->lastBuffer)
  {
    std::lock_guard<std::mutex> lk(m_dvTunnel->stateMtx);
    Release(m_dvTunnel->lastBuffer);
    m_dvTunnel->lastBuffer = nullptr;
    m_dvTunnel->cbRegistered = false;
  }
  else if (m_dvTunnel)
  {
    m_dvTunnel->cbRegistered = false;
  }

  auto plane = m_DRM->GetVideoPlane();
  if (!plane)
    return;

  // disable video plane
  m_DRM->AddProperty(plane, "FB_ID", 0);
  m_DRM->AddProperty(plane, "CRTC_ID", 0);
}

void CVideoLayerBridgeDRMPRIME::Acquire(CVideoBufferDRMPRIME* buffer, uint32_t fbId)
{
  // release the buffer that is no longer presented on screen
  Release(m_prev_buffer);

  // release the buffer currently being presented next call
  m_prev_buffer = m_buffer;
  m_prev_fb_id = m_fb_id;

  // reference count the buffer that is going to be presented on screen
  m_buffer = buffer;
  m_fb_id = fbId;
  m_buffer->Acquire();
}

void CVideoLayerBridgeDRMPRIME::Release(CVideoBufferDRMPRIME* buffer)
{
  if (!buffer)
    return;

  buffer->Release();
}

bool CVideoLayerBridgeDRMPRIME::PrepareBuffer(CVideoBufferDRMPRIME* buffer)
{
  if (!buffer->AcquireDescriptor())
  {
    CLog::Log(LOGERROR, "CVideoLayerBridgeDRMPRIME::{} - failed to acquire descriptor",
              __FUNCTION__);
    return false;
  }

  const auto identity =
      DRMPRIME::GetDmaBufIdentity(buffer->GetDescriptor(), buffer->GetWidth(), buffer->GetHeight());
  if (!identity)
  {
    buffer->ReleaseDescriptor();
    CLog::Log(LOGERROR, "CVideoLayerBridgeDRMPRIME::{} - failed to identify buffer memory",
              __FUNCTION__);
    return false;
  }

  uint32_t fbId = m_fbCache.Lookup(*identity);
  if (!fbId)
  {
    fbId = CreateFramebuffer(buffer);
    if (!fbId)
    {
      buffer->ReleaseDescriptor();
      return false;
    }
    m_fbCache.Insert(*identity, fbId);
  }
  buffer->ReleaseDescriptor();

  if (m_buffer != buffer)
    Acquire(buffer, fbId);
  else
    m_fb_id = fbId;

  // reap after the id shift so protection covers the new presented pair
  for (uint32_t doomed : m_fbCache.Reap({m_fb_id, m_prev_fb_id}))
    drmModeRmFB(m_DRM->GetFileDescriptor(), doomed);

  return true;
}

uint32_t CVideoLayerBridgeDRMPRIME::CreateFramebuffer(CVideoBufferDRMPRIME* buffer)
{
  AVDRMFrameDescriptor* descriptor = buffer->GetDescriptor();
  uint32_t fbId = 0;
  uint32_t objectHandles[AV_DRM_MAX_PLANES] = {};
  uint32_t handles[4] = {}, pitches[4] = {}, offsets[4] = {}, flags = 0;
  uint64_t modifier[4] = {};
  int ret = 0;

  // convert Prime FD to GEM handle
  for (int object = 0; object < descriptor->nb_objects; object++)
  {
    ret = drmPrimeFDToHandle(m_DRM->GetFileDescriptor(), descriptor->objects[object].fd,
                             &objectHandles[object]);
    if (ret < 0)
    {
      CLog::Log(LOGERROR,
                "CVideoLayerBridgeDRMPRIME::{} - failed to convert prime fd {} to gem handle {}, "
                "ret = {}",
                __FUNCTION__, descriptor->objects[object].fd, objectHandles[object], ret);
      break;
    }
  }

  if (ret == 0)
  {
    AVDRMLayerDescriptor* layer = &descriptor->layers[0];

    for (int plane = 0; plane < layer->nb_planes; plane++)
    {
      int object = layer->planes[plane].object_index;
      uint32_t handle = objectHandles[object];
      if (handle)
      {
        handles[plane] = handle;
        pitches[plane] = layer->planes[plane].pitch;
        offsets[plane] = layer->planes[plane].offset;
        modifier[plane] = descriptor->objects[object].format_modifier;
      }
    }

    if (modifier[0] && modifier[0] != DRM_FORMAT_MOD_INVALID)
      flags = DRM_MODE_FB_MODIFIERS;

    // add the video frame FB
    ret = drmModeAddFB2WithModifiers(m_DRM->GetFileDescriptor(), buffer->GetWidth(),
                                     buffer->GetHeight(), layer->format, handles, pitches, offsets,
                                     modifier, &fbId, flags);
    if (ret < 0)
      CLog::Log(LOGERROR,
                "CVideoLayerBridgeDRMPRIME::{} - failed to add fb, format {:#x} modifier {:#x} "
                "ret = {}",
                __FUNCTION__, layer->format, modifier[0], ret);
  }

  // close the GEM handles now: the fb holds its own references, and the
  // dedup entry drops with them, so a later importer of this dma-buf (the
  // screencap EGL import) solely owns a fresh handle instead of sharing ours
  for (int i = 0; i < AV_DRM_MAX_PLANES; i++)
  {
    if (objectHandles[i])
    {
      struct drm_gem_close gem_close;
      gem_close.handle = objectHandles[i];
      drmIoctl(m_DRM->GetFileDescriptor(), DRM_IOCTL_GEM_CLOSE, &gem_close);
    }
  }

  if (ret < 0)
    return 0;

  return fbId;
}

void CVideoLayerBridgeDRMPRIME::OnDvGuiFrame(struct gbm_bo* bo, bool guiActive)
{
  if (!m_dvTunnel)
    return;

  if (!guiActive)
  {
    bool needClearRepack = false;
    {
      std::lock_guard<std::mutex> lk(m_dvTunnel->stateMtx);
      if (!m_dvTunnel->hasGui)
        return;
      m_dvTunnel->hasGui = false;
      std::fill(m_dvTunnel->guiRowDirty.begin(), m_dvTunnel->guiRowDirty.end(), 0);
      const double videoAgeMs =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                    m_dvTunnel->lastVideoTime)
              .count();
      needClearRepack = (videoAgeMs >= 120.0 && m_dvTunnel->hasMeta && m_dvTunnel->dstW != 0 &&
                         m_dvTunnel->dstH != 0 && m_dvTunnel->lastBuffer != nullptr);
    }
    if (!needClearRepack)
      return;
    std::lock_guard<std::mutex> lk(m_dvTunnel->stateMtx);
    CVideoBufferDRMPRIME* lb = m_dvTunnel->lastBuffer;
    if (!lb || !lb->AcquireDescriptor())
      return;
    AVDRMFrameDescriptor* desc = lb->GetDescriptor();
    if (!desc || desc->nb_objects < 1 || desc->nb_layers < 1 || desc->layers[0].nb_planes < 2)
    {
      lb->ReleaseDescriptor();
      return;
    }
    const int fd0 = desc->objects[0].fd;
    const size_t sz = desc->objects[0].size;
    auto* src = static_cast<uint8_t*>(mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd0, 0));
    if (src == MAP_FAILED)
    {
      lb->ReleaseDescriptor();
      return;
    }
    struct dma_buf_sync syncStart = {DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ};
    ioctl(fd0, DMA_BUF_IOCTL_SYNC, &syncStart);
    const uint32_t dstW = m_dvTunnel->dstW;
    const uint32_t srcW = lb->GetWidth();
    const uint32_t srcH = lb->GetHeight();
    const int outIdx = (m_dvTunnel->bufIdx + 1) % DV_NUM_BUFS;
    auto& ob = m_dvTunnel->bufs[outIdx];
    m_dvTunnel->yBase = src + desc->layers[0].planes[0].offset;
    m_dvTunnel->uvBase = src + desc->layers[0].planes[1].offset;
    m_dvTunnel->dstBase = ob.map;
    m_dvTunnel->srcW = srcW;
    m_dvTunnel->srcH = srcH;
    m_dvTunnel->yPitch = static_cast<uint32_t>(desc->layers[0].planes[0].pitch);
    m_dvTunnel->uvPitch = static_cast<uint32_t>(desc->layers[0].planes[1].pitch);
    m_dvTunnel->dstPitch = ob.pitch;
    const bool fast1to1 = (m_dvTunnel->rectX0 == 0 && m_dvTunnel->rectW == dstW && srcW == dstW &&
                           m_dvTunnel->rectH == srcH && (m_dvTunnel->rectY0 & 1u) == 0 &&
                           (srcW & 3u) == 0 && (srcH & 1u) == 0);
    m_dvTunnel->metaPatchedInPack = (fast1to1 && dstW >= 3072u);
    m_dvTunnel->RunPack(false);
    struct dma_buf_sync syncEnd = {DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ};
    ioctl(fd0, DMA_BUF_IOCTL_SYNC, &syncEnd);
    munmap(src, sz);
    lb->ReleaseDescriptor();
    if (!m_dvTunnel->metaPatchedInPack)
      PatchMetadata3072(ob.map, dstW, ob.pitch, m_dvTunnel->ccmPkt);
    m_dvTunnel->bufIdx = outIdx;
    m_dvTunnel->currentFbId = ob.fbId;
    m_DRM->SetDvTunnelFb(ob.fbId);
    return;
  }

  if (!bo)
    return;

  // Throttle repeated GUI readbacks while video is actively playing to avoid
  // stalling the render thread on uncached Panfrost BO reads every frame.
  {
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(m_dvTunnel->stateMtx);
    const double videoAgeMs =
        std::chrono::duration<double, std::milli>(now - m_dvTunnel->lastVideoTime).count();
    const double guiAgeMs =
        std::chrono::duration<double, std::milli>(now - m_dvTunnel->lastGuiReadTime).count();
    if (m_dvTunnel->hasGui && videoAgeMs < 120.0 && guiAgeMs < 220.0)
      return;
  }

  const uint32_t fmt = gbm_bo_get_format(bo);
  const uint64_t mod = gbm_bo_get_modifier(bo);
  if (fmt != DRM_FORMAT_ARGB8888 ||
      (mod != DRM_FORMAT_MOD_LINEAR && mod != DRM_FORMAT_MOD_INVALID))
  {
    if (!m_dvTunnel->warnedUnsupportedGui)
    {
      CLog::Log(LOGWARNING,
                "CVideoLayerBridgeDRMPRIME: DV OSD expects linear ARGB8888, got fmt {:#x} mod {:#x}",
                fmt, mod);
      m_dvTunnel->warnedUnsupportedGui = true;
    }
    return;
  }

  const uint32_t gw = gbm_bo_get_width(bo);
  const uint32_t gh = gbm_bo_get_height(bo);
  if (gw == 0 || gh == 0)
    return;

  uint32_t stride = 0;
  void* mapData = nullptr;
  void* mapped = nullptr;
  int primeFd = gbm_bo_get_fd(bo);
  size_t primeSz = 0;
  if (primeFd >= 0)
  {
    stride = gbm_bo_get_stride(bo);
    primeSz = static_cast<size_t>(stride) * gh;
    mapped = mmap(nullptr, primeSz, PROT_READ, MAP_SHARED, primeFd, 0);
    if (mapped == MAP_FAILED)
    {
      mapped = nullptr;
      close(primeFd);
      primeFd = -1;
    }
    else
    {
      struct dma_buf_sync syncStart = {DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ};
      ioctl(primeFd, DMA_BUF_IOCTL_SYNC, &syncStart);
    }
  }
  if (!mapped)
    mapped = gbm_bo_map(bo, 0, 0, gw, gh, GBM_BO_TRANSFER_READ, &stride, &mapData);
  if (!mapped)
  {
    if (!m_dvTunnel->warnedUnsupportedGui)
    {
      CLog::Log(LOGWARNING, "CVideoLayerBridgeDRMPRIME: gbm_bo_map failed for DV OSD overlay");
      m_dvTunnel->warnedUnsupportedGui = true;
    }
    return;
  }

  std::lock_guard<std::mutex> lk(m_dvTunnel->stateMtx);
  const bool prevHasGui = m_dvTunnel->hasGui;
  const size_t totalPx = static_cast<size_t>(gw) * gh;
  const bool resized = (m_dvTunnel->guiW != gw || m_dvTunnel->guiH != gh ||
                        m_dvTunnel->guiPixels.size() != totalPx ||
                        m_dvTunnel->guiConv.size() != totalPx);
  const bool lutChanged = (m_dvTunnel->guiConvUseLut != m_dvTunnel->useLut);
  m_dvTunnel->guiW = gw;
  m_dvTunnel->guiH = gh;
  if (resized)
  {
    m_dvTunnel->guiPixels.assign(totalPx, 0);
    m_dvTunnel->guiConv.assign(totalPx, 0);
    m_dvTunnel->guiRowDirty.assign(gh, 0);
  }
  m_dvTunnel->guiResized = resized;
  m_dvTunnel->guiLutChanged = lutChanged;
  m_dvTunnel->guiConvUseLut = m_dvTunnel->useLut;
  m_dvTunnel->guiMapBase = static_cast<const uint8_t*>(mapped);
  m_dvTunnel->guiMapStride = stride;

  if (!m_dvTunnel->poolStarted)
    m_dvTunnel->StartPool();
  m_dvTunnel->RunWorkers(1, false);
  if (primeFd >= 0)
  {
    struct dma_buf_sync syncEnd = {DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ};
    ioctl(primeFd, DMA_BUF_IOCTL_SYNC, &syncEnd);
    munmap(mapped, primeSz);
    close(primeFd);
  }
  else
  {
    gbm_bo_unmap(bo, mapData);
  }
  m_dvTunnel->lastGuiReadTime = std::chrono::steady_clock::now();

  bool anyAlpha = false;
  uint32_t dirtyRows = 0;
  uint32_t firstY = gh;
  uint32_t lastY = 0;
  for (uint32_t y = 0; y < gh; ++y)
  {
    if (m_dvTunnel->guiRowDirty[y])
    {
      anyAlpha = true;
      ++dirtyRows;
      if (y < firstY)
        firstY = y;
      lastY = y;
    }
  }
  m_dvTunnel->hasGui = anyAlpha;
  if (!m_dvTunnel->hasMeta || m_dvTunnel->dstW == 0 || m_dvTunnel->dstH == 0)
    return;
  if (!anyAlpha && !prevHasGui)
    return;

  // During active video playback, let the very next RenderDvTunnelFrame()
  // composite the updated GUI (or clear it) in a single pass instead of packing 4K twice.
  const double videoAgeMs =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                m_dvTunnel->lastVideoTime)
          .count();
  if (videoAgeMs < 120.0)
  {
    if (anyAlpha && !m_dvTunnel->loggedGuiComposite)
    {
      CLog::Log(LOGINFO,
                "CVideoLayerBridgeDRMPRIME: DV tunnel GUI/OSD overlay compositing active "
                "({}x{} -> {}x{}, dirty={} rows [{}..{}], mode={})",
                gw, gh, m_dvTunnel->dstW, m_dvTunnel->dstH, dirtyRows, firstY, lastY,
                m_dvTunnel->useLut ? "IPT-gray" : "BT2020-PQ");
      m_dvTunnel->loggedGuiComposite = true;
    }
    return;
  }

  // Paused or OSD just closed: re-pack immediately from the retained clean decoder buffer.
  CVideoBufferDRMPRIME* lb = m_dvTunnel->lastBuffer;
  if (!lb)
    return;
  if (!lb->AcquireDescriptor())
    return;
  AVDRMFrameDescriptor* desc = lb->GetDescriptor();
  if (!desc || desc->nb_objects < 1 || desc->nb_layers < 1 || desc->layers[0].nb_planes < 2)
  {
    lb->ReleaseDescriptor();
    return;
  }
  const int fd0 = desc->objects[0].fd;
  const size_t sz = desc->objects[0].size;
  auto* src = static_cast<uint8_t*>(mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd0, 0));
  if (src == MAP_FAILED)
  {
    lb->ReleaseDescriptor();
    return;
  }
  struct dma_buf_sync syncStart = {DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ};
  ioctl(fd0, DMA_BUF_IOCTL_SYNC, &syncStart);

  const uint32_t dstW = m_dvTunnel->dstW;
  const uint32_t dstH = m_dvTunnel->dstH;
  const uint32_t srcW = lb->GetWidth();
  const uint32_t srcH = lb->GetHeight();
  const int outIdx = (m_dvTunnel->bufIdx + 1) % DV_NUM_BUFS;
  auto& ob = m_dvTunnel->bufs[outIdx];
  int32_t rx0 =
      std::clamp(static_cast<int32_t>(m_dvTunnel->lastDestRect.x1), 0, static_cast<int32_t>(dstW)) &
      ~1;
  int32_t ry0 =
      std::clamp(static_cast<int32_t>(m_dvTunnel->lastDestRect.y1), 0, static_cast<int32_t>(dstH)) &
      ~1;
  int32_t rx1 =
      std::clamp(static_cast<int32_t>(m_dvTunnel->lastDestRect.x2 + 1.0f), 0,
                 static_cast<int32_t>(dstW)) &
      ~1;
  int32_t ry1 =
      std::clamp(static_cast<int32_t>(m_dvTunnel->lastDestRect.y2 + 1.0f), 0,
                 static_cast<int32_t>(dstH)) &
      ~1;
  if (rx1 <= rx0 || ry1 <= ry0)
  {
    rx0 = 0;
    ry0 = 0;
    rx1 = static_cast<int32_t>(dstW);
    ry1 = static_cast<int32_t>(dstH);
  }
  m_dvTunnel->yBase = src + desc->layers[0].planes[0].offset;
  m_dvTunnel->uvBase = src + desc->layers[0].planes[1].offset;
  m_dvTunnel->dstBase = ob.map;
  m_dvTunnel->srcW = srcW;
  m_dvTunnel->srcH = srcH;
  m_dvTunnel->yPitch = static_cast<uint32_t>(desc->layers[0].planes[0].pitch);
  m_dvTunnel->uvPitch = static_cast<uint32_t>(desc->layers[0].planes[1].pitch);
  m_dvTunnel->dstPitch = ob.pitch;
  m_dvTunnel->rectX0 = static_cast<uint32_t>(rx0);
  m_dvTunnel->rectY0 = static_cast<uint32_t>(ry0);
  m_dvTunnel->rectW = static_cast<uint32_t>(rx1 - rx0);
  m_dvTunnel->rectH = static_cast<uint32_t>(ry1 - ry0);
  const bool fast1to1 = (m_dvTunnel->rectX0 == 0 && m_dvTunnel->rectW == dstW && srcW == dstW &&
                         m_dvTunnel->rectH == srcH && (m_dvTunnel->rectY0 & 1u) == 0 &&
                         (srcW & 3u) == 0 && (srcH & 1u) == 0);
  m_dvTunnel->metaPatchedInPack = (fast1to1 && dstW >= 3072u);
  m_dvTunnel->RunPack(anyAlpha);

  struct dma_buf_sync syncEnd = {DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ};
  ioctl(fd0, DMA_BUF_IOCTL_SYNC, &syncEnd);
  munmap(src, sz);
  lb->ReleaseDescriptor();

  if (!m_dvTunnel->metaPatchedInPack)
    PatchMetadata3072(ob.map, dstW, ob.pitch, m_dvTunnel->ccmPkt);
  m_dvTunnel->bufIdx = outIdx;
  m_dvTunnel->currentFbId = ob.fbId;
  m_DRM->SetDvTunnelFb(ob.fbId);

  if (anyAlpha && !m_dvTunnel->loggedGuiComposite)
  {
    CLog::Log(LOGINFO,
              "CVideoLayerBridgeDRMPRIME: DV tunnel GUI/OSD overlay compositing active "
              "({}x{} -> {}x{}, dirty={} rows [{}..{}], mode={})",
              gw, gh, dstW, dstH, dirtyRows, firstY, lastY,
              m_dvTunnel->useLut ? "IPT-gray" : "BT2020-PQ");
    m_dvTunnel->loggedGuiComposite = true;
  }
}

bool CVideoLayerBridgeDRMPRIME::RenderDvTunnelFrame(CVideoBufferDRMPRIME* buffer,
                                                    const CRect& destRect)
{
  if (!m_dvTunnel)
    m_dvTunnel = std::make_unique<DvTunnelState>(m_DRM->GetFileDescriptor());
  if (!m_dvTunnel->cbRegistered)
  {
    m_DRM->SetDvGuiCallback(
        [this](struct gbm_bo* bo, bool rendered) { OnDvGuiFrame(bo, rendered); });
    m_dvTunnel->cbRegistered = true;
  }

  if (!buffer->AcquireDescriptor())
    return false;

  AVDRMFrameDescriptor* desc = buffer->GetDescriptor();
  if (!desc || desc->nb_objects < 1 || desc->nb_layers < 1 || desc->layers[0].nb_planes < 2 ||
      desc->layers[0].format != DRM_FORMAT_NV15 ||
      desc->objects[0].format_modifier != DRM_FORMAT_MOD_LINEAR)
  {
    if (!m_dvTunnel->warnedUnsupportedFmt && desc && desc->nb_layers >= 1)
    {
      CLog::Log(LOGWARNING,
                "CVideoLayerBridgeDRMPRIME: DV tunnel expects linear NV15, got format {:#x} mod "
                "{:#x}",
                desc->layers[0].format,
                desc->nb_objects > 0 ? desc->objects[0].format_modifier : 0);
      m_dvTunnel->warnedUnsupportedFmt = true;
    }
    buffer->ReleaseDescriptor();
    return false;
  }

  const RESOLUTION_INFO mode = m_DRM->GetCurrentMode();
  const uint32_t dstW = static_cast<uint32_t>(mode.iScreenWidth);
  const uint32_t dstH = static_cast<uint32_t>(mode.iScreenHeight);
  if (!m_dvTunnel->EnsureBuffers(dstW, dstH))
  {
    buffer->ReleaseDescriptor();
    return false;
  }

  if (const AVFrame* avf = buffer->GetAVFrame())
  {
    if (const AVFrameSideData* sd = av_frame_get_side_data(avf, AV_FRAME_DATA_DOVI_METADATA))
    {
      const auto* dovi = reinterpret_cast<const AVDOVIMetadata*>(sd->data);
      const bool isIdentity =
          BuildPreshiftedLuts(dovi, m_dvTunnel->lutY, m_dvTunnel->lutCb, m_dvTunnel->lutCr);
      m_dvTunnel->useLut = !isIdentity;
      BuildCcmPacket128(dovi, m_dvTunnel->ccmPkt);
      m_dvTunnel->hasMeta = true;
    }
  }

  if (!m_dvTunnel->hasMeta)
  {
    buffer->ReleaseDescriptor();
    return false;
  }

  const int fd0 = desc->objects[0].fd;
  const size_t sz = desc->objects[0].size;
  auto* src = static_cast<uint8_t*>(mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd0, 0));
  if (src == MAP_FAILED)
  {
    buffer->ReleaseDescriptor();
    return false;
  }

  struct dma_buf_sync syncStart = {DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ};
  ioctl(fd0, DMA_BUF_IOCTL_SYNC, &syncStart);

  std::lock_guard<std::mutex> lk(m_dvTunnel->stateMtx);
  const int outIdx = (m_dvTunnel->bufIdx + 1) % DV_NUM_BUFS;
  auto& ob = m_dvTunnel->bufs[outIdx];
  const uint32_t srcW = buffer->GetWidth();
  const uint32_t srcH = buffer->GetHeight();

  int32_t rx0 = std::clamp(static_cast<int32_t>(destRect.x1), 0, static_cast<int32_t>(dstW)) & ~1;
  int32_t ry0 = std::clamp(static_cast<int32_t>(destRect.y1), 0, static_cast<int32_t>(dstH)) & ~1;
  int32_t rx1 =
      std::clamp(static_cast<int32_t>(destRect.x2 + 1.0f), 0, static_cast<int32_t>(dstW)) & ~1;
  int32_t ry1 =
      std::clamp(static_cast<int32_t>(destRect.y2 + 1.0f), 0, static_cast<int32_t>(dstH)) & ~1;
  if (rx1 <= rx0 || ry1 <= ry0)
  {
    rx0 = 0;
    ry0 = 0;
    rx1 = static_cast<int32_t>(dstW);
    ry1 = static_cast<int32_t>(dstH);
  }

  m_dvTunnel->yBase = src + desc->layers[0].planes[0].offset;
  m_dvTunnel->uvBase = src + desc->layers[0].planes[1].offset;
  m_dvTunnel->dstBase = ob.map;
  m_dvTunnel->srcW = srcW;
  m_dvTunnel->srcH = srcH;
  m_dvTunnel->yPitch = static_cast<uint32_t>(desc->layers[0].planes[0].pitch);
  m_dvTunnel->uvPitch = static_cast<uint32_t>(desc->layers[0].planes[1].pitch);
  m_dvTunnel->dstPitch = ob.pitch;
  m_dvTunnel->rectX0 = static_cast<uint32_t>(rx0);
  m_dvTunnel->rectY0 = static_cast<uint32_t>(ry0);
  m_dvTunnel->rectW = static_cast<uint32_t>(rx1 - rx0);
  m_dvTunnel->rectH = static_cast<uint32_t>(ry1 - ry0);
  if (m_dvTunnel->useLut)
  {
    m_dvTunnel->blkEven = m_dvTunnel->lutY[0] | m_dvTunnel->lutCb[512];
    m_dvTunnel->blkOdd = m_dvTunnel->lutY[0] | m_dvTunnel->lutCr[512];
  }
  else
  {
    m_dvTunnel->blkEven = PackPxId(64, 512);
    m_dvTunnel->blkOdd = PackPxId(64, 512);
  }

  const bool blendGui = m_dvTunnel->hasGui;
  if (blendGui && m_dvTunnel->guiConvUseLut != m_dvTunnel->useLut)
    m_dvTunnel->ReconvertGuiConv(m_dvTunnel->useLut);
  const bool fast1to1 = (m_dvTunnel->rectX0 == 0 && m_dvTunnel->rectW == dstW && srcW == dstW &&
                         m_dvTunnel->rectH == srcH && (m_dvTunnel->rectY0 & 1u) == 0 &&
                         (srcW & 3u) == 0 && (srcH & 1u) == 0);
  if (m_dvTunnel->lastBuffer != buffer)
  {
    Release(m_dvTunnel->lastBuffer);
    m_dvTunnel->lastBuffer = buffer;
    m_dvTunnel->lastBuffer->Acquire();
  }
  m_dvTunnel->lastDestRect = destRect;
  m_dvTunnel->lastVideoTime = std::chrono::steady_clock::now();

  m_dvTunnel->metaPatchedInPack = (fast1to1 && dstW >= 3072u);

  m_dvTunnel->RunPack(blendGui);

  struct dma_buf_sync syncEnd = {DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ};
  ioctl(fd0, DMA_BUF_IOCTL_SYNC, &syncEnd);
  munmap(src, sz);
  buffer->ReleaseDescriptor();

  if (!m_dvTunnel->metaPatchedInPack)
    PatchMetadata3072(ob.map, dstW, ob.pitch, m_dvTunnel->ccmPkt);

  if (!m_dvTunnel->loggedFrame0)
  {
    const uint32_t crc = VerifyMetadataInFb(ob.map, dstW, ob.pitch);
    CLog::Log(LOGINFO,
              "CVideoLayerBridgeDRMPRIME: HiSTB DV tunnel active ({}x{} -> {}x{} rect {}x{}+{}+{}, "
              "path={}, CRC32={:#010x})",
              srcW, srcH, dstW, dstH, m_dvTunnel->rectW, m_dvTunnel->rectH, m_dvTunnel->rectX0,
              m_dvTunnel->rectY0, m_dvTunnel->useLut ? "LUT-CPU4" : "ID-CPU4", crc);
    m_dvTunnel->loggedFrame0 = true;
  }

  m_dvTunnel->bufIdx = outIdx;
  m_dvTunnel->currentFbId = ob.fbId;

  m_DRM->SetDvTunnelFb(ob.fbId);
  if (auto* vplane = m_DRM->GetVideoPlane())
  {
    m_DRM->AddProperty(vplane, "FB_ID", 0);
    m_DRM->AddProperty(vplane, "CRTC_ID", 0);
  }

  return true;
}

void CVideoLayerBridgeDRMPRIME::Configure(CVideoBufferDRMPRIME* buffer)
{
  // a new renderer generation brings a new buffer pool; old entries can never match again
  m_fbCache.InvalidateAll();
  for (uint32_t doomed : m_fbCache.Reap({m_fb_id, m_prev_fb_id}))
    drmModeRmFB(m_DRM->GetFileDescriptor(), doomed);

  if (m_dvTunnel)
  {
    std::lock_guard<std::mutex> lk(m_dvTunnel->stateMtx);
    if (m_dvTunnel->lastBuffer)
    {
      Release(m_dvTunnel->lastBuffer);
      m_dvTunnel->lastBuffer = nullptr;
    }
    m_dvTunnel->loggedFrame0 = false;
    m_dvTunnel->loggedGuiComposite = false;
    m_dvTunnel->warnedUnsupportedFmt = false;
    m_dvTunnel->hasMeta = false;
  }

  auto plane = m_DRM->GetVideoPlane();
  if (!plane)
    return;

  const VideoPicture& picture = buffer->GetPicture();

  std::optional<uint64_t> colorEncoding =
      plane->GetPropertyEnumValue("COLOR_ENCODING", GetColorEncoding(picture));
  if (colorEncoding)
    m_DRM->AddProperty(plane, "COLOR_ENCODING", colorEncoding.value());

  std::optional<uint64_t> colorRange =
      plane->GetPropertyEnumValue("COLOR_RANGE", GetColorRange(picture));
  if (colorRange)
    m_DRM->AddProperty(plane, "COLOR_RANGE", colorRange.value());
}

void CVideoLayerBridgeDRMPRIME::SetVideoPlane(CVideoBufferDRMPRIME* buffer, const CRect& destRect)
{
  if (m_DRM->IsDvTunnelActive())
  {
    if (RenderDvTunnelFrame(buffer, destRect))
      return;
    m_DRM->SetDvTunnelFb(0);
  }
  else if (m_DRM->GetDvTunnelFb() != 0)
  {
    m_DRM->SetDvTunnelFb(0);
  }

  auto plane = m_DRM->GetVideoPlane();
  if (!plane)
    return;

  if (!PrepareBuffer(buffer))
    return;

  m_DRM->AddProperty(plane, "FB_ID", m_fb_id);
  m_DRM->AddProperty(plane, "CRTC_ID", m_DRM->GetCrtc()->GetCrtcId());
  m_DRM->AddProperty(plane, "SRC_X", 0);
  m_DRM->AddProperty(plane, "SRC_Y", 0);
  m_DRM->AddProperty(plane, "SRC_W", buffer->GetWidth() << 16);
  m_DRM->AddProperty(plane, "SRC_H", buffer->GetHeight() << 16);
  m_DRM->AddProperty(plane, "CRTC_X", static_cast<int32_t>(destRect.x1) & ~1);
  m_DRM->AddProperty(plane, "CRTC_Y", static_cast<int32_t>(destRect.y1) & ~1);
  m_DRM->AddProperty(plane, "CRTC_W", (static_cast<uint32_t>(destRect.Width()) + 1) & ~1);
  m_DRM->AddProperty(plane, "CRTC_H", (static_cast<uint32_t>(destRect.Height()) + 1) & ~1);
}

void CVideoLayerBridgeDRMPRIME::UpdateVideoPlane()
{
  if (m_DRM->IsDvTunnelActive() && m_dvTunnel && m_dvTunnel->currentFbId != 0)
  {
    m_DRM->SetDvTunnelFb(m_dvTunnel->currentFbId);
    if (auto* vplane = m_DRM->GetVideoPlane())
    {
      m_DRM->AddProperty(vplane, "FB_ID", 0);
      m_DRM->AddProperty(vplane, "CRTC_ID", 0);
    }
    return;
  }

  if (!m_buffer || !m_fb_id)
    return;

  auto plane = m_DRM->GetVideoPlane();
  if (!plane)
    return;

  m_DRM->AddProperty(plane, "FB_ID", m_fb_id);
  m_DRM->AddProperty(plane, "CRTC_ID", m_DRM->GetCrtc()->GetCrtcId());
}
