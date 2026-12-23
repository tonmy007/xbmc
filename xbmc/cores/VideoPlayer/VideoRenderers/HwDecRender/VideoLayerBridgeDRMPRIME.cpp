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
#include "cores/VideoPlayer/DVDCodecs/Video/DvSource.h"
#include "utils/log.h"
#include "windowing/WinSystem.h"
#include "windowing/gbm/WinSystemGbm.h"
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
#include <libavutil/rational.h>
}

using namespace KODI::WINDOWING::GBM;
using namespace DRMPRIME;

namespace
{

constexpr int DV_NUM_BUFS = 3;
constexpr int DV_NUM_WORKERS = 4;

bool HistbHdrHwEnabled()
{
  static const bool enabled = [] {
    const char* env = std::getenv("KODI_HISTB_HDR_HW");
    return env && std::atoi(env) != 0;
  }();
  return enabled;
}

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

inline uint32_t ReadSourceSample(const uint8_t* row, uint32_t x, bool p010)
{
  if (!p010)
    return ReadNv15Sample(row, x);
  const uint8_t* p = row + static_cast<size_t>(x) * 2u;
  const uint32_t v = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
  return (v >> 6) & 0x3FFu;
}

inline void StoreNv15Group(uint8_t* p, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3)
{
  const uint64_t v = (static_cast<uint64_t>(s0 & 0x3FFu)) |
                     (static_cast<uint64_t>(s1 & 0x3FFu) << 10) |
                     (static_cast<uint64_t>(s2 & 0x3FFu) << 20) |
                     (static_cast<uint64_t>(s3 & 0x3FFu) << 30);
  p[0] = static_cast<uint8_t>(v);
  p[1] = static_cast<uint8_t>(v >> 8);
  p[2] = static_cast<uint8_t>(v >> 16);
  p[3] = static_cast<uint8_t>(v >> 24);
  p[4] = static_cast<uint8_t>(v >> 32);
}

inline float HableCurve(float x)
{
  constexpr float A = 0.15f;
  constexpr float B = 0.5f;
  constexpr float C = 0.1f;
  constexpr float D = 0.2f;
  constexpr float E = 0.02f;
  constexpr float F = 0.3f;
  return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F;
}

inline float PqEotfNorm(float e)
{
  constexpr float m1 = 2610.0f / 16384.0f;
  constexpr float m2 = 2523.0f / 32.0f;
  constexpr float c1 = 3424.0f / 4096.0f;
  constexpr float c2 = 2413.0f / 4096.0f * 32.0f;
  constexpr float c3 = 2392.0f / 4096.0f * 32.0f;
  e = std::clamp(e, 0.0f, 1.0f);
  const float y = std::pow(e, 1.0f / m2);
  const float num = std::max(0.0f, y - c1);
  const float den = std::max(1e-6f, c2 - c3 * y);
  return std::pow(num / den, 1.0f / m1);
}

inline float PqOetfNorm(float lin)
{
  constexpr float m1 = 2610.0f / 16384.0f;
  constexpr float m2 = 2523.0f / 32.0f;
  constexpr float c1 = 3424.0f / 4096.0f;
  constexpr float c2 = 2413.0f / 4096.0f * 32.0f;
  constexpr float c3 = 2392.0f / 4096.0f * 32.0f;
  lin = std::clamp(lin, 0.0f, 1.0f);
  const float lm1 = std::pow(lin, m1);
  return std::pow((c1 + c2 * lm1) / (1.0f + c3 * lm1), m2);
}

// FFmpeg dovi_meta.h: the output of rgb_to_lms_matrix feeds a BT.2020
// LMS->RGB matrix based on Hunt-Pointer-Estevez without crosstalk. This is
// the exact inverse of the BT.2100 RGB->LMS matrix
// [1688 2146 262; 683 2951 462; 99 309 3688] / 4096.
constexpr float kLmsToRgb[9] = {
    3.436606694333f, -2.506452118656f, 0.069845424323f,
    -0.791329555599f, 1.983600451792f, -0.192270896193f,
    -0.025949899691f, -0.098913714712f, 1.124863614402f};

// FFmpeg libavcodec/dovi_rpu.c ff_dovi_color_default fallback, used only when
// the RPU omits the color metadata.
constexpr float kDefaultP5YccToRgb[9] = {
    9575.0f / 8192.0f, 0.0f, 14742.0f / 8192.0f,
    9575.0f / 8192.0f, -1754.0f / 8192.0f, -4383.0f / 8192.0f,
    9575.0f / 8192.0f, 17372.0f / 8192.0f, 0.0f};
constexpr float kDefaultP5RgbToLms[9] = {
    5845.0f / 16384.0f, 9702.0f / 16384.0f, 837.0f / 16384.0f,
    2568.0f / 16384.0f, 12256.0f / 16384.0f, 1561.0f / 16384.0f,
    0.0f, 679.0f / 16384.0f, 15705.0f / 16384.0f};

struct DvFallbackPx
{
  float y;
  float cb;
  float cr;
};

} // namespace

struct CVideoLayerBridgeDRMPRIME::DvFallbackState
{
  struct Buffer
  {
    uint32_t handle = 0;
    uint32_t fbId = 0;
    uint32_t pitch = 0;
    uint32_t size = 0;
    uint8_t* map = nullptr;
  };

  int drmFd = -1;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t format = 0;
  uint32_t uvOffset = 0;
  std::array<Buffer, DV_NUM_BUFS> bufs;
  int bufIdx = 0;
  uint32_t currentFbId = 0;
  std::array<uint32_t, 1024> lutY{};
  std::array<uint32_t, 1024> lutCb{};
  std::array<uint32_t, 1024> lutCr{};
  std::array<float, 4096> pqEotf{};
  std::array<float, 4096> pqOetf{};
  std::array<float, 4096> hlgEotf{};
  std::array<float, 4096> toneLut{};
  float yccM[9]{};
  float yccOff[3]{};
  float lmsM[9]{};
  bool isIpt = false;
  bool staticLutsReady = false;
  bool toneLutReady = false;
  float toneKeyMaxLum = -1.0f;
  float toneKeyMaxCll = -1.0f;
  float toneKeyMaxFall = -1.0f;
  struct ReshapeKey
  {
    bool valid = false;
    int blBits = 0;
    int denom = 0;
    std::array<uint8_t, 3> np{};
    std::array<std::array<uint16_t, 9>, 3> pivots{};
    std::array<std::array<uint8_t, 8>, 3> mapping{};
    std::array<std::array<uint8_t, 8>, 3> order{};
    std::array<std::array<std::array<int64_t, 3>, 8>, 3> coef{};
    bool operator==(const ReshapeKey& o) const
    {
      return valid == o.valid && blBits == o.blBits && denom == o.denom && np == o.np &&
             pivots == o.pivots && mapping == o.mapping && order == o.order && coef == o.coef;
    }
  };
  ReshapeKey reshapeKey{};
  bool reshapeKeySet = false;

  std::array<std::thread, DV_NUM_WORKERS - 1> workers;
  std::mutex poolMtx;
  std::condition_variable poolStart;
  std::condition_variable poolDone;
  int poolGen = 0;
  int poolRemaining = 0;
  bool poolQuit = false;
  bool poolStarted = false;
  unsigned poolThreads = 1;
  const uint8_t* jobYBase = nullptr;
  const uint8_t* jobUvBase = nullptr;
  uint8_t* jobDstBase = nullptr;
  uint32_t jobSrcYPitch = 0;
  uint32_t jobSrcUVPitch = 0;
  uint32_t jobW = 0;
  uint32_t jobH = 0;
  bool jobHdr10 = false;
  bool jobHlg = false;
  bool jobP010 = false;

  bool loggedFirst = false;
  uint64_t frameCount = 0;
  double avgConvMs = 0.0;

  explicit DvFallbackState(int fd) : drmFd(fd) {}
  ~DvFallbackState()
  {
    StopPool();
    FreeBuffers();
  }

  static inline uint32_t Quantize(float v, uint32_t maxValue)
  {
    if (!(v > 0.0f))
      return 0;
    if (v >= static_cast<float>(maxValue))
      return maxValue;
    return static_cast<uint32_t>(v + 0.5f);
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
    width = 0;
    height = 0;
    format = 0;
    uvOffset = 0;
    bufIdx = 0;
    currentFbId = 0;
  }

  bool EnsureBuffers(uint32_t w, uint32_t h, uint32_t fmt)
  {
    if (width == w && height == h && format == fmt && bufs[0].fbId != 0)
      return true;

    FreeBuffers();
    const bool nv15 = fmt == DRM_FORMAT_NV15;
    if (w < 64 || h < 64 || (w & 3u) || (h & 1u))
      return false;

    const uint32_t minPitch = nv15 ? ((w + 3u) / 4u) * 5u : w;
    uint32_t wantPitch = (minPitch + 63u) & ~63u;

    for (auto& b : bufs)
    {
      struct drm_mode_create_dumb cd = {};
      cd.width = w;
      cd.height = h;
      // 16bpp dumb memory is enough for both NV12 (1.5 B/px) and NV15 (1.875 B/px).
      cd.bpp = 16;
      if (ioctl(drmFd, DRM_IOCTL_MODE_CREATE_DUMB, &cd) < 0)
      {
        CLog::Log(LOGERROR,
                  "CVideoLayerBridgeDRMPRIME: DV fallback CREATE_DUMB {}x{} bpp={} failed: {}", w, h,
                  cd.bpp, strerror(errno));
        FreeBuffers();
        return false;
      }
      b.handle = cd.handle;
      b.size = cd.size;

      uint32_t pitch = wantPitch;
      const uint64_t maxPitch =
          (static_cast<uint64_t>(cd.size) * 2u) / (static_cast<uint64_t>(h) * 3u);
      if (pitch > maxPitch)
        pitch = static_cast<uint32_t>(maxPitch & ~63u);
      if (pitch < minPitch)
      {
        CLog::Log(LOGERROR,
                  "CVideoLayerBridgeDRMPRIME: DV fallback dumb pitch too small {} < {} (size {})",
                  pitch, minPitch, cd.size);
        FreeBuffers();
        return false;
      }
      b.pitch = pitch;

      struct drm_mode_map_dumb md = {};
      md.handle = cd.handle;
      if (ioctl(drmFd, DRM_IOCTL_MODE_MAP_DUMB, &md) < 0)
      {
        CLog::Log(LOGERROR, "CVideoLayerBridgeDRMPRIME: DV fallback MAP_DUMB failed: {}",
                  strerror(errno));
        FreeBuffers();
        return false;
      }
      b.map = static_cast<uint8_t*>(
          mmap(nullptr, b.size, PROT_READ | PROT_WRITE, MAP_SHARED, drmFd, md.offset));
      if (b.map == MAP_FAILED)
      {
        b.map = nullptr;
        CLog::Log(LOGERROR, "CVideoLayerBridgeDRMPRIME: DV fallback mmap failed: {}",
                  strerror(errno));
        FreeBuffers();
        return false;
      }

      uint32_t handles[2] = {b.handle, b.handle};
      uint32_t pitches[2] = {pitch, pitch};
      uint32_t offsets[2] = {0, pitch * h};
      if (drmModeAddFB2(drmFd, w, h, fmt, handles, pitches, offsets, &b.fbId, 0) != 0)
      {
        CLog::Log(LOGERROR, "CVideoLayerBridgeDRMPRIME: DV fallback AddFB2 fmt={:#x} {}x{} failed: {}",
                  fmt, w, h, strerror(errno));
        FreeBuffers();
        return false;
      }
    }

    width = w;
    height = h;
    format = fmt;
    uvOffset = bufs[0].pitch * h;
    bufIdx = 0;
    currentFbId = 0;
    return true;
  }

  void BuildToneLut(float maxLum, float maxCll, float maxFall)
  {
    maxLum = std::clamp(maxLum, 100.0f, 10000.0f);
    maxCll = std::clamp(maxCll, 1.0f, 10000.0f);
    maxFall = std::clamp(maxFall, 1.0f, maxCll);
    float lum = 0.5f * std::min(maxCll, maxLum) + 0.2f * std::max(maxCll, maxLum) +
                0.3f * maxFall;
    lum = std::clamp(lum, 100.0f, 4000.0f);
    const float wp = lum / 100.0f;
    const float hableWp = HableCurve(wp);
    for (int i = 0; i < 4096; ++i)
    {
      const float t = static_cast<float>(i) / 4095.0f;
      const float lin = t * t;
      const float nits = lin * 10000.0f;
      const float x = nits / 50.0f;
      float v = HableCurve(x) / hableWp;
      v = std::clamp(v, 0.0f, 1.0f);
      toneLut[i] = std::pow(v, 1.0f / 2.2f);
    }
  }

  void InitStaticLuts()
  {
    if (staticLutsReady)
      return;
    for (int i = 0; i < 4096; ++i)
    {
      const float e = static_cast<float>(i) / 4095.0f;
      pqEotf[i] = PqEotfNorm(e);
      const float t = e;
      const float lin = (t * t) * (t * t);
      pqOetf[i] = PqOetfNorm(lin);
      constexpr float hlgA = 0.17883277f;
      constexpr float hlgB = 0.28466892f;
      constexpr float hlgC = 0.55991073f;
      const float hlgLin =
          e <= 0.5f ? (e * e) / 3.0f : (std::exp((e - hlgC) / hlgA) + hlgB) / 12.0f;
      // HLG reference peak is 1000 nits; toneLut expects PQ-linear normalized to 10000 nits.
      hlgEotf[i] = hlgLin * 0.1f;
    }
    staticLutsReady = true;
  }

  void RebuildToneLut(float maxLum, float maxCll, float maxFall)
  {
    if (toneLutReady && maxLum == toneKeyMaxLum && maxCll == toneKeyMaxCll &&
        maxFall == toneKeyMaxFall)
      return;
    BuildToneLut(maxLum, maxCll, maxFall);
    toneKeyMaxLum = maxLum;
    toneKeyMaxCll = maxCll;
    toneKeyMaxFall = maxFall;
    toneLutReady = true;
  }

  void RebuildPreshifted(const AVDOVIMetadata* dovi,
                         const AVDOVIRpuDataHeader* hdr,
                         const AVDOVIDataMapping* dm)
  {
    ReshapeKey key;
    key.valid = true;
    key.blBits = hdr->bl_bit_depth ? hdr->bl_bit_depth : 10;
    key.denom = hdr->coef_log2_denom ? hdr->coef_log2_denom : 23;
    for (int c = 0; c < 3; ++c)
    {
      const AVDOVIReshapingCurve& cv = dm->curves[c];
      const int np = std::clamp<int>(cv.num_pivots, 0, AV_DOVI_MAX_PIECES + 1);
      key.np[c] = static_cast<uint8_t>(np);
      for (int i = 0; i < np; ++i)
        key.pivots[c][i] = cv.pivots[i];
      const int pieces = std::clamp(np - 1, 0, AV_DOVI_MAX_PIECES);
      for (int p = 0; p < pieces; ++p)
      {
        key.mapping[c][p] = static_cast<uint8_t>(cv.mapping_idc[p]);
        if (cv.mapping_idc[p] == AV_DOVI_MAPPING_POLYNOMIAL)
        {
          const int ord = std::clamp<int>(cv.poly_order[p], 0, 2);
          key.order[c][p] = cv.poly_order[p];
          for (int k = 0; k <= ord; ++k)
            key.coef[c][p][k] = cv.poly_coef[p][k];
        }
      }
    }
    if (reshapeKeySet && key == reshapeKey)
      return;
    BuildPreshiftedLuts(dovi, lutY.data(), lutCb.data(), lutCr.data());
    reshapeKey = key;
    reshapeKeySet = true;
  }

  void RebuildTablesNonDv(const VideoPicture& picture)
  {
    InitStaticLuts();
    isIpt = false;
    float maxLum = 1000.0f;
    float maxCll = 1000.0f;
    float maxFall = 400.0f;
    if (picture.hasDisplayMetadata && picture.displayMetadata.has_luminance &&
        picture.displayMetadata.max_luminance.den != 0)
    {
      const double ml = av_q2d(picture.displayMetadata.max_luminance);
      if (ml > 0.0)
      {
        maxLum = static_cast<float>(ml);
        maxCll = maxLum;
      }
    }
    if (picture.hasLightMetadata)
    {
      if (picture.lightMetadata.MaxCLL > 0)
        maxCll = static_cast<float>(picture.lightMetadata.MaxCLL);
      if (picture.lightMetadata.MaxFALL > 0)
        maxFall = static_cast<float>(picture.lightMetadata.MaxFALL);
    }
    RebuildToneLut(maxLum, maxCll, maxFall);
  }

  void RebuildTables(const AVDOVIMetadata* dovi)
  {
    InitStaticLuts();
    const AVDOVIRpuDataHeader* hdr = av_dovi_get_header(dovi);
    const AVDOVIDataMapping* dm = av_dovi_get_mapping(dovi);
    RebuildPreshifted(dovi, hdr, dm);
    const AVDOVIColorMetadata* cm = av_dovi_get_color(dovi);
    isIpt = ClassifyDvSource(dovi, 0) == DvSourceType::IPT;

    auto q2f = [](const AVRational& r) { return static_cast<float>(av_q2d(r)); };

    bool haveYcc = false;
    bool haveLms = false;
    if (cm)
    {
      for (int i = 0; i < 9; ++i)
      {
        yccM[i] = q2f(cm->ycc_to_rgb_matrix[i]);
        lmsM[i] = q2f(cm->rgb_to_lms_matrix[i]);
        if (yccM[i] != 0.0f)
          haveYcc = true;
        if (lmsM[i] != 0.0f)
          haveLms = true;
      }
      for (int i = 0; i < 3; ++i)
        yccOff[i] = q2f(cm->ycc_to_rgb_offset[i]);
    }
    if (!haveYcc)
    {
      for (int i = 0; i < 9; ++i)
        yccM[i] = kDefaultP5YccToRgb[i];
      yccOff[0] = 0.0625f;
      yccOff[1] = 0.5f;
      yccOff[2] = 0.5f;
    }
    if (!haveLms)
    {
      for (int i = 0; i < 9; ++i)
        lmsM[i] = kDefaultP5RgbToLms[i];
    }

    if (isIpt)
    {
      // M = fixed LMS->RGB * RPU rgb->LMS, so the hot loop applies one 3x3.
      float m[9];
      for (int r = 0; r < 3; ++r)
      {
        for (int c = 0; c < 3; ++c)
        {
          m[r * 3 + c] = kLmsToRgb[r * 3 + 0] * lmsM[0 * 3 + c] +
                         kLmsToRgb[r * 3 + 1] * lmsM[1 * 3 + c] +
                         kLmsToRgb[r * 3 + 2] * lmsM[2 * 3 + c];
        }
      }
      std::memcpy(lmsM, m, sizeof(m));
    }

    // Match CToneMappers::GetLuminanceValue() (Kodi Hable): 0.5*min(maxCLL,maxLum) +
    // 0.2*max(maxCLL,maxLum) + 0.3*maxFALL, sourced from RPU L6/L1/color metadata.
    const AVDOVIDmData* l1 = av_dovi_find_level(dovi, 1);
    const AVDOVIDmData* l6 = av_dovi_find_level(dovi, 6);
    const AVDOVIColorMetadata* cmeta = av_dovi_get_color(dovi);
    float maxLum = 1000.0f;
    float maxCll = 1000.0f;
    float maxFall = 400.0f;
    if (l6 && l6->l6.max_luminance > 0)
    {
      maxLum = static_cast<float>(l6->l6.max_luminance);
      maxCll = l6->l6.max_cll > 0 ? static_cast<float>(l6->l6.max_cll) : maxLum;
      maxFall = l6->l6.max_fall > 0 ? static_cast<float>(l6->l6.max_fall) : maxCll;
    }
    else if (l1 && l1->l1.max_pq > 0 && l1->l1.max_pq <= 4095)
    {
      maxLum = PqEotfNorm(static_cast<float>(l1->l1.max_pq) / 4095.0f) * 10000.0f;
      maxCll = maxLum;
      maxFall = (l1->l1.avg_pq > 0 && l1->l1.avg_pq <= 4095)
                    ? PqEotfNorm(static_cast<float>(l1->l1.avg_pq) / 4095.0f) * 10000.0f
                    : maxLum;
    }
    else if (cmeta && cmeta->source_max_pq > 0 && cmeta->source_max_pq <= 4095)
    {
      maxLum = PqEotfNorm(static_cast<float>(cmeta->source_max_pq) / 4095.0f) * 10000.0f;
      maxCll = maxLum;
      maxFall = maxLum;
    }
    RebuildToneLut(maxLum, maxCll, maxFall);
  }

  inline uint32_t PqCodeIdx(float v) const
  {
    v = std::clamp(v, 0.0f, 1.0f);
    return static_cast<uint32_t>(v * 4095.0f + 0.5f);
  }

  // Convert 4 adjacent luma pixels of one row (sharing two 4:2:0 chroma pairs).
  // Arrays keep the matrix arithmetic auto-vectorizable on aarch64/x86; table
  // lookups are nearest-neighbour (4096 entries is well below 10-bit output
  // quantisation error).
  inline void Convert4(const uint8_t* yRow,
                       uint32_t x,
                       uint32_t c0,
                       uint32_t c1,
                       uint32_t c2,
                       uint32_t c3,
                       bool hdr10Out,
                       bool hlgIn,
                       bool p010,
                       float oy[4],
                       float ocb[4],
                       float ocr[4]) const
  {
    float r[4];
    float g[4];
    float b[4];

    if (isIpt)
    {
      float v0[4];
      float v1[4];
      float v2[4];
      const uint32_t cbl0 = lutCb[c0];
      const uint32_t crl0 = lutCr[c1];
      const uint32_t cbl1 = lutCb[c2];
      const uint32_t crl1 = lutCr[c3];
      const float cb0 =
          static_cast<float>(((cbl0 >> 12) & 0xFF0u) | ((cbl0 >> 4) & 0xFu)) * (1.0f / 4096.0f) -
          yccOff[1];
      const float cr0 =
          static_cast<float>(((crl0 >> 12) & 0xFF0u) | ((crl0 >> 4) & 0xFu)) * (1.0f / 4096.0f) -
          yccOff[2];
      const float cb1 =
          static_cast<float>(((cbl1 >> 12) & 0xFF0u) | ((cbl1 >> 4) & 0xFu)) * (1.0f / 4096.0f) -
          yccOff[1];
      const float cr1 =
          static_cast<float>(((crl1 >> 12) & 0xFF0u) | ((crl1 >> 4) & 0xFu)) * (1.0f / 4096.0f) -
          yccOff[2];
      v1[0] = v1[1] = cb0;
      v1[2] = v1[3] = cb1;
      v2[0] = v2[1] = cr0;
      v2[2] = v2[3] = cr1;
      for (int k = 0; k < 4; ++k)
      {
        const uint32_t yl = lutY[ReadSourceSample(yRow, x + k, p010)];
        const uint32_t y12 = ((yl >> 4) & 0xFF0u) | (yl & 0xFu);
        v0[k] = static_cast<float>(y12) * (1.0f / 4096.0f) - yccOff[0];
      }

      float rp[4];
      float gp[4];
      float bp[4];
      for (int k = 0; k < 4; ++k)
      {
        rp[k] = yccM[0] * v0[k] + yccM[1] * v1[k] + yccM[2] * v2[k];
        gp[k] = yccM[3] * v0[k] + yccM[4] * v1[k] + yccM[5] * v2[k];
        bp[k] = yccM[6] * v0[k] + yccM[7] * v1[k] + yccM[8] * v2[k];
      }
      float rl[4];
      float gl[4];
      float bl[4];
      for (int k = 0; k < 4; ++k)
      {
        rl[k] = pqEotf[PqCodeIdx(rp[k])];
        gl[k] = pqEotf[PqCodeIdx(gp[k])];
        bl[k] = pqEotf[PqCodeIdx(bp[k])];
      }
      for (int k = 0; k < 4; ++k)
      {
        r[k] = std::clamp(lmsM[0] * rl[k] + lmsM[1] * gl[k] + lmsM[2] * bl[k], 0.0f, 1.0f);
        g[k] = std::clamp(lmsM[3] * rl[k] + lmsM[4] * gl[k] + lmsM[5] * bl[k], 0.0f, 1.0f);
        b[k] = std::clamp(lmsM[6] * rl[k] + lmsM[7] * gl[k] + lmsM[8] * bl[k], 0.0f, 1.0f);
      }
    }
    else
    {
      const float cb0 = (static_cast<float>(c0) - 512.0f) / 896.0f;
      const float cr0 = (static_cast<float>(c1) - 512.0f) / 896.0f;
      const float cb1 = (static_cast<float>(c2) - 512.0f) / 896.0f;
      const float cr1 = (static_cast<float>(c3) - 512.0f) / 896.0f;
      float rp[4];
      float gp[4];
      float bp[4];
      for (int k = 0; k < 4; ++k)
      {
        const float y = (static_cast<float>(ReadSourceSample(yRow, x + k, p010)) - 64.0f) / 876.0f;
        const float cb = (k < 2) ? cb0 : cb1;
        const float cr = (k < 2) ? cr0 : cr1;
        rp[k] = y + 1.4746f * cr;
        gp[k] = y - 0.164553f * cb - 0.571353f * cr;
        bp[k] = y + 1.8814f * cb;
      }
      const float* eotf = hlgIn ? hlgEotf.data() : pqEotf.data();
      for (int k = 0; k < 4; ++k)
      {
        r[k] = std::clamp(eotf[PqCodeIdx(rp[k])], 0.0f, 1.0f);
        g[k] = std::clamp(eotf[PqCodeIdx(gp[k])], 0.0f, 1.0f);
        b[k] = std::clamp(eotf[PqCodeIdx(bp[k])], 0.0f, 1.0f);
      }
    }

    if (hdr10Out)
    {
      float rp[4];
      float gp[4];
      float bp[4];
      for (int k = 0; k < 4; ++k)
      {
        const float tr = std::sqrt(std::sqrt(r[k]));
        const float tg = std::sqrt(std::sqrt(g[k]));
        const float tb = std::sqrt(std::sqrt(b[k]));
        rp[k] = pqOetf[static_cast<uint32_t>(tr * 4095.0f + 0.5f)];
        gp[k] = pqOetf[static_cast<uint32_t>(tg * 4095.0f + 0.5f)];
        bp[k] = pqOetf[static_cast<uint32_t>(tb * 4095.0f + 0.5f)];
      }
      for (int k = 0; k < 4; ++k)
      {
        oy[k] = 0.2627f * rp[k] + 0.6780f * gp[k] + 0.0593f * bp[k];
        ocb[k] = (bp[k] - oy[k]) / 1.8814f;
        ocr[k] = (rp[k] - oy[k]) / 1.4746f;
      }
      return;
    }

    // BT.2020 linear -> BT.709 linear -> Hable tone map -> gamma 1/2.2 (Kodi shader).
    float r7[4];
    float g7[4];
    float b7[4];
    for (int k = 0; k < 4; ++k)
    {
      r7[k] = 1.660491f * r[k] - 0.587641f * g[k] - 0.072850f * b[k];
      g7[k] = -0.124550f * r[k] + 1.132900f * g[k] - 0.008350f * b[k];
      b7[k] = -0.018151f * r[k] - 0.100579f * g[k] + 1.118730f * b[k];
    }
    float rd[4];
    float gd[4];
    float bd[4];
    for (int k = 0; k < 4; ++k)
    {
      const float tr = std::sqrt(std::clamp(r7[k], 0.0f, 1.0f));
      const float tg = std::sqrt(std::clamp(g7[k], 0.0f, 1.0f));
      const float tb = std::sqrt(std::clamp(b7[k], 0.0f, 1.0f));
      rd[k] = toneLut[static_cast<uint32_t>(tr * 4095.0f + 0.5f)];
      gd[k] = toneLut[static_cast<uint32_t>(tg * 4095.0f + 0.5f)];
      bd[k] = toneLut[static_cast<uint32_t>(tb * 4095.0f + 0.5f)];
    }
    for (int k = 0; k < 4; ++k)
    {
      oy[k] = 0.2126f * rd[k] + 0.7152f * gd[k] + 0.0722f * bd[k];
      ocb[k] = (bd[k] - oy[k]) / 1.8556f;
      ocr[k] = (rd[k] - oy[k]) / 1.5748f;
    }
  }

  void ConvertRows(const uint8_t* yBase,
                   const uint8_t* uvBase,
                   uint32_t srcYPitch,
                   uint32_t srcUVPitch,
                   uint32_t w,
                   uint32_t yStart,
                   uint32_t yEnd,
                   bool hdr10Out,
                   bool hlgIn,
                   bool p010,
                   uint8_t* dstBase) const
  {
    // Destination FB pitch is in bytes (NV15 pitch != width, NV12 pitch may be 64B aligned).
    const uint32_t dstPitch = bufs[0].pitch;
    const uint32_t uvPlane = uvOffset;

    for (uint32_t y = yStart; y < yEnd; y += 2)
    {
      const uint8_t* yRow0 = yBase + static_cast<size_t>(y) * srcYPitch;
      const uint8_t* yRow1 = yBase + static_cast<size_t>(y + 1) * srcYPitch;
      const uint8_t* uvRow = uvBase + static_cast<size_t>(y >> 1) * srcUVPitch;
      uint8_t* outY0 = dstBase + static_cast<size_t>(y) * dstPitch;
      uint8_t* outY1 = dstBase + static_cast<size_t>(y + 1) * dstPitch;
      uint8_t* outUV = dstBase + uvPlane + static_cast<size_t>(y >> 1) * dstPitch;

      for (uint32_t x = 0; x < w; x += 4)
      {
        // Source NV15 UV row stores Cb,Cr pairs: sample x=Cb0, x+1=Cr0, x+2=Cb1, x+3=Cr1.
        const uint32_t c0 = ReadSourceSample(uvRow, x + 0, p010);
        const uint32_t c1 = ReadSourceSample(uvRow, x + 1, p010);
        const uint32_t c2 = ReadSourceSample(uvRow, x + 2, p010);
        const uint32_t c3 = ReadSourceSample(uvRow, x + 3, p010);

        float y0[4], cb0[4], cr0[4];
        float y1[4], cb1[4], cr1[4];
        Convert4(yRow0, x, c0, c1, c2, c3, hdr10Out, hlgIn, p010, y0, cb0, cr0);
        Convert4(yRow1, x, c0, c1, c2, c3, hdr10Out, hlgIn, p010, y1, cb1, cr1);

        const float avgCb0 = (cb0[0] + cb0[1] + cb1[0] + cb1[1]) * 0.25f;
        const float avgCr0 = (cr0[0] + cr0[1] + cr1[0] + cr1[1]) * 0.25f;
        const float avgCb1 = (cb0[2] + cb0[3] + cb1[2] + cb1[3]) * 0.25f;
        const float avgCr1 = (cr0[2] + cr0[3] + cr1[2] + cr1[3]) * 0.25f;

        if (hdr10Out)
        {
          uint32_t yOut0[4];
          uint32_t yOut1[4];
          for (int k = 0; k < 4; ++k)
          {
            yOut0[k] = Quantize(64.0f + 876.0f * y0[k], 1023u);
            yOut1[k] = Quantize(64.0f + 876.0f * y1[k], 1023u);
          }
          const uint32_t u0 = Quantize(512.0f + 896.0f * avgCb0, 1023u);
          const uint32_t v0 = Quantize(512.0f + 896.0f * avgCr0, 1023u);
          const uint32_t u1 = Quantize(512.0f + 896.0f * avgCb1, 1023u);
          const uint32_t v1 = Quantize(512.0f + 896.0f * avgCr1, 1023u);
          StoreNv15Group(outY0 + (x >> 2) * 5u, yOut0[0], yOut0[1], yOut0[2], yOut0[3]);
          StoreNv15Group(outY1 + (x >> 2) * 5u, yOut1[0], yOut1[1], yOut1[2], yOut1[3]);
          StoreNv15Group(outUV + (x >> 2) * 5u, u0, v0, u1, v1);
        }
        else
        {
          for (int k = 0; k < 4; ++k)
          {
            outY0[x + k] = static_cast<uint8_t>(Quantize(16.0f + 219.0f * y0[k], 255u));
            outY1[x + k] = static_cast<uint8_t>(Quantize(16.0f + 219.0f * y1[k], 255u));
          }
          outUV[x + 0] = static_cast<uint8_t>(Quantize(128.0f + 224.0f * avgCb0, 255u));
          outUV[x + 1] = static_cast<uint8_t>(Quantize(128.0f + 224.0f * avgCr0, 255u));
          outUV[x + 2] = static_cast<uint8_t>(Quantize(128.0f + 224.0f * avgCb1, 255u));
          outUV[x + 3] = static_cast<uint8_t>(Quantize(128.0f + 224.0f * avgCr1, 255u));
        }
      }
    }
  }

  void StartPool()
  {
    if (poolStarted)
      return;
    unsigned hw = std::thread::hardware_concurrency();
    poolThreads = std::clamp(hw ? hw : 1u, 1u, static_cast<unsigned>(DV_NUM_WORKERS));
    poolQuit = false;
    poolGen = 0;
    poolRemaining = 0;
    for (unsigned i = 1; i < poolThreads; ++i)
      workers[i - 1] = std::thread([this, i]() { WorkerLoop(static_cast<int>(i - 1)); });
    poolStarted = true;
  }

  void StopPool()
  {
    if (!poolStarted)
      return;
    {
      std::lock_guard<std::mutex> lk(poolMtx);
      poolQuit = true;
    }
    poolStart.notify_all();
    for (unsigned i = 1; i < poolThreads; ++i)
    {
      if (workers[i - 1].joinable())
        workers[i - 1].join();
    }
    poolStarted = false;
    poolThreads = 1;
  }

  void WorkerLoop(int idx)
  {
    int myGen = 0;
    for (;;)
    {
      const uint8_t* yBase;
      const uint8_t* uvBase;
      uint8_t* dstBase;
      uint32_t srcYPitch;
      uint32_t srcUVPitch;
      uint32_t w;
      uint32_t h;
      bool hdr10Out;
      bool hlgIn;
      bool p010;
      unsigned nthreads;
      {
        std::unique_lock<std::mutex> lk(poolMtx);
        poolStart.wait(lk, [&] { return poolQuit || poolGen != myGen; });
        if (poolQuit)
          return;
        myGen = poolGen;
        yBase = jobYBase;
        uvBase = jobUvBase;
        dstBase = jobDstBase;
        srcYPitch = jobSrcYPitch;
        srcUVPitch = jobSrcUVPitch;
        w = jobW;
        h = jobH;
        hdr10Out = jobHdr10;
        hlgIn = jobHlg;
        p010 = jobP010;
        nthreads = poolThreads;
      }
      const uint32_t pairs = h / 2;
      const uint32_t p0 = (pairs * static_cast<uint32_t>(idx + 1)) / nthreads;
      const uint32_t p1 = (pairs * static_cast<uint32_t>(idx + 2)) / nthreads;
      ConvertRows(yBase, uvBase, srcYPitch, srcUVPitch, w, p0 * 2, p1 * 2, hdr10Out, hlgIn, p010,
                  dstBase);
      {
        std::lock_guard<std::mutex> lk(poolMtx);
        if (--poolRemaining == 0)
          poolDone.notify_one();
      }
    }
  }

  void ConvertFrame(const uint8_t* yBase,
                    const uint8_t* uvBase,
                    uint32_t srcYPitch,
                    uint32_t srcUVPitch,
                    uint32_t w,
                    uint32_t h,
                    bool hdr10Out,
                    bool hlgIn,
                    bool p010,
                    uint8_t* dstBase)
  {
    unsigned hw = std::thread::hardware_concurrency();
    const unsigned wantThreads =
        std::clamp(hw ? hw : 1u, 1u, static_cast<unsigned>(DV_NUM_WORKERS));
    if (h < 256 || wantThreads <= 1)
    {
      ConvertRows(yBase, uvBase, srcYPitch, srcUVPitch, w, 0, h, hdr10Out, hlgIn, p010, dstBase);
      return;
    }
    StartPool();
    if (poolThreads <= 1)
    {
      ConvertRows(yBase, uvBase, srcYPitch, srcUVPitch, w, 0, h, hdr10Out, hlgIn, p010, dstBase);
      return;
    }

    const uint32_t pairs = h / 2;
    {
      std::lock_guard<std::mutex> lk(poolMtx);
      jobYBase = yBase;
      jobUvBase = uvBase;
      jobDstBase = dstBase;
      jobSrcYPitch = srcYPitch;
      jobSrcUVPitch = srcUVPitch;
      jobW = w;
      jobH = h;
      jobHdr10 = hdr10Out;
      jobHlg = hlgIn;
      jobP010 = p010;
      poolRemaining = static_cast<int>(poolThreads - 1);
      ++poolGen;
    }
    poolStart.notify_all();
    const uint32_t p1 = pairs / poolThreads;
    ConvertRows(yBase, uvBase, srcYPitch, srcUVPitch, w, 0, p1 * 2, hdr10Out, hlgIn, p010,
                dstBase);
    {
      std::unique_lock<std::mutex> lk(poolMtx);
      poolDone.wait(lk, [&] { return poolRemaining == 0; });
    }
  }

};

namespace
{

const char* DvFallbackModeName(DvOutputMode mode)
{
  switch (mode)
  {
    case DvOutputMode::HDR10_FALLBACK:
      return "HDR10_FALLBACK";
    case DvOutputMode::SDR_FALLBACK:
      return "SDR_FALLBACK";
    case DvOutputMode::TV_TUNNEL:
      return "TV_TUNNEL";
    default:
      return "NORMAL";
  }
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
  DestroyDvFallback();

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

void CVideoLayerBridgeDRMPRIME::DestroyDvFallback()
{
  m_dvFallbackFbId = 0;
  m_dvFallbackReleasePending = false;
  m_dvFallback.reset();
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
  if (plane)
  {
    // disable video plane
    m_DRM->AddProperty(plane, "FB_ID", 0);
    m_DRM->AddProperty(plane, "CRTC_ID", 0);
  }
  DestroyDvFallback();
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


bool CVideoLayerBridgeDRMPRIME::RenderDvFallbackFrame(CVideoBufferDRMPRIME* buffer,
                                                      uint32_t& fbId,
                                                      uint32_t& fbWidth,
                                                      uint32_t& fbHeight)
{
  if (m_dvFallbackPath == DvFallbackPath::NONE)
    return false;
  const bool nonDv = m_dvFallbackPath == DvFallbackPath::HDR10_TO_SDR;
  const bool hdr10Out = m_dvFallbackPath == DvFallbackPath::HDR10;
  const DvOutputMode mode =
      hdr10Out ? DvOutputMode::HDR10_FALLBACK : DvOutputMode::SDR_FALLBACK;

  if (!buffer->AcquireDescriptor())
    return false;

  AVDRMFrameDescriptor* desc = buffer->GetDescriptor();
  const uint32_t layerFmt = (desc && desc->nb_layers >= 1) ? desc->layers[0].format : 0;
  const bool srcNv15 = layerFmt == DRM_FORMAT_NV15;
  const bool srcP010 = nonDv && layerFmt == DRM_FORMAT_P010;
  if (!desc || desc->nb_objects < 1 || desc->nb_layers < 1 || desc->layers[0].nb_planes < 2 ||
      desc->objects[0].format_modifier != DRM_FORMAT_MOD_LINEAR || (!srcNv15 && !srcP010))
  {
    buffer->ReleaseDescriptor();
    return false;
  }

  const AVFrame* avf = buffer->GetAVFrame();
  if (!avf)
  {
    buffer->ReleaseDescriptor();
    return false;
  }

  const AVDOVIMetadata* dovi = nullptr;
  bool isIpt = false;
  bool hlgIn = false;
  if (!nonDv)
  {
    const AVFrameSideData* doviSd = av_frame_get_side_data(avf, AV_FRAME_DATA_DOVI_METADATA);
    if (!doviSd || !doviSd->data)
    {
      buffer->ReleaseDescriptor();
      return false;
    }
    dovi = reinterpret_cast<const AVDOVIMetadata*>(doviSd->data);
    isIpt = ClassifyDvSource(dovi, 0) == DvSourceType::IPT;
    hlgIn = !isIpt && avf->color_trc == AVCOL_TRC_ARIB_STD_B67;

    // Defensive: HDR10 fallback conversion is only selected for IPT sources in Configure().
    if (hdr10Out && !isIpt)
    {
      buffer->ReleaseDescriptor();
      return false;
    }
  }
  else
  {
    hlgIn = buffer->GetPicture().hdrToSdrHlg;
  }

  const uint32_t srcW = buffer->GetWidth();
  const uint32_t srcH = buffer->GetHeight();
  const uint32_t outFmt = hdr10Out ? DRM_FORMAT_NV15 : DRM_FORMAT_NV12;
  if (!m_dvFallback)
    m_dvFallback = std::make_unique<DvFallbackState>(m_DRM->GetFileDescriptor());

  if (!m_dvFallback->EnsureBuffers(srcW, srcH, outFmt))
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

  const uint32_t yPitch = static_cast<uint32_t>(desc->layers[0].planes[0].pitch);
  const uint32_t uvPitch = static_cast<uint32_t>(desc->layers[0].planes[1].pitch);
  const uint8_t* yBase = src + desc->layers[0].planes[0].offset;
  const uint8_t* uvBase = src + desc->layers[0].planes[1].offset;

  const auto t0 = std::chrono::steady_clock::now();
  if (nonDv)
    m_dvFallback->RebuildTablesNonDv(buffer->GetPicture());
  else
    m_dvFallback->RebuildTables(dovi);
  const int outIdx = (m_dvFallback->bufIdx + 1) % DV_NUM_BUFS;
  auto& ob = m_dvFallback->bufs[outIdx];
  m_dvFallback->ConvertFrame(yBase, uvBase, yPitch, uvPitch, srcW, srcH, hdr10Out, hlgIn, srcP010,
                             ob.map);
  const double convMs =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  m_dvFallback->frameCount++;
  m_dvFallback->avgConvMs = m_dvFallback->avgConvMs * 0.9 + convMs * 0.1;

  struct dma_buf_sync syncEnd = {DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ};
  ioctl(fd0, DMA_BUF_IOCTL_SYNC, &syncEnd);
  munmap(src, sz);
  buffer->ReleaseDescriptor();

  m_dvFallback->bufIdx = outIdx;
  m_dvFallback->currentFbId = ob.fbId;
  fbId = ob.fbId;
  fbWidth = srcW;
  fbHeight = srcH;

  if (!m_dvFallback->loggedFirst || (m_dvFallback->frameCount % 240u) == 0u)
  {
    CLog::Log(LOGINFO,
              "CVideoLayerBridgeDRMPRIME: DV fallback mode={} {}x{} fmt={} src={} ipt={} hlg={} "
              "conv={:.1f}ms avg={:.1f}ms frame={}",
              DvFallbackModeName(mode), srcW, srcH, hdr10Out ? "NV15" : "NV12",
              srcP010 ? "P010" : "NV15", isIpt, hlgIn, convMs, m_dvFallback->avgConvMs,
              m_dvFallback->frameCount);
    m_dvFallback->loggedFirst = true;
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

  // Decide the per-stream DV route once per renderer generation. Non-DV pictures,
  // P7/P8 HDR10 baselayers and TV-Led tunnel mode all take the unmodified plane path.
  m_dvFallbackPath = DvFallbackPath::NONE;
  if (buffer)
  {
    const VideoPicture& picture = buffer->GetPicture();
    const DvSourceType dvSource = picture.dvSource;
    if (dvSource != DvSourceType::NONE)
    {
      if (auto* winSystem = dynamic_cast<CWinSystemGbm*>(CServiceBroker::GetWinSystem()))
      {
        const DvOutputMode mode = winSystem->GetDvOutputMode(false);
        if (mode == DvOutputMode::HDR10_FALLBACK && dvSource == DvSourceType::IPT)
          m_dvFallbackPath = DvFallbackPath::HDR10;
        else if (mode == DvOutputMode::SDR_FALLBACK && dvSource == DvSourceType::IPT)
          m_dvFallbackPath = DvFallbackPath::SDR;
      }
    }
    else if (picture.hdrToSdrFallback)
    {
      if (HistbHdrHwEnabled() && !picture.hdrToSdrHlg)
      {
        static bool logged = false;
        if (!logged)
        {
          logged = true;
          CLog::Log(LOGINFO, "HistbHdrHw: skip CPU HDR10->SDR fallback, use VDP hardware path");
        }
      }
      else
      {
        static bool loggedHlg = false;
        if (!loggedHlg && picture.hdrToSdrHlg)
        {
          loggedHlg = true;
          CLog::Log(LOGINFO, "HistbHdrHw: HLG->SDR uses CPU fallback (dedicated HLG hardware LUT not enabled)");
        }
        m_dvFallbackPath = DvFallbackPath::HDR10_TO_SDR;
      }
    }
  }
  if (m_dvFallbackPath == DvFallbackPath::NONE)
  {
    if (m_dvFallback && m_dvFallbackFbId == 0)
      DestroyDvFallback();
  }
  else if (m_dvFallback)
  {
    m_dvFallback->loggedFirst = false;
    m_dvFallback->frameCount = 0;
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
  // Safe point to release buffers after the normal plane has replaced the fallback FB.
  if (m_dvFallbackReleasePending)
  {
    DestroyDvFallback();
  }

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

  if (m_dvFallbackPath != DvFallbackPath::NONE)
  {
    uint32_t fallbackFb = 0;
    uint32_t fallbackW = 0;
    uint32_t fallbackH = 0;
    if (RenderDvFallbackFrame(buffer, fallbackFb, fallbackW, fallbackH))
    {
      m_dvFallbackFbId = fallbackFb;
      ApplyVideoPlaneFb(fallbackFb, fallbackW, fallbackH, destRect);
      return;
    }
  }

  if (!PrepareBuffer(buffer))
    return;

  ApplyVideoPlaneFb(m_fb_id, buffer->GetWidth(), buffer->GetHeight(), destRect);
  if (m_dvFallbackFbId != 0)
  {
    m_dvFallbackFbId = 0;
    m_dvFallbackReleasePending = true;
  }
}

void CVideoLayerBridgeDRMPRIME::ApplyVideoPlaneFb(uint32_t fbId,
                                                  uint32_t width,
                                                  uint32_t height,
                                                  const CRect& destRect)
{
  auto plane = m_DRM->GetVideoPlane();
  if (!plane)
    return;

  m_DRM->AddProperty(plane, "FB_ID", fbId);
  m_DRM->AddProperty(plane, "CRTC_ID", m_DRM->GetCrtc()->GetCrtcId());
  m_DRM->AddProperty(plane, "SRC_X", 0);
  m_DRM->AddProperty(plane, "SRC_Y", 0);
  m_DRM->AddProperty(plane, "SRC_W", width << 16);
  m_DRM->AddProperty(plane, "SRC_H", height << 16);
  m_DRM->AddProperty(plane, "CRTC_X", static_cast<int32_t>(destRect.x1) & ~1);
  m_DRM->AddProperty(plane, "CRTC_Y", static_cast<int32_t>(destRect.y1) & ~1);
  m_DRM->AddProperty(plane, "CRTC_W", (static_cast<uint32_t>(destRect.Width()) + 1) & ~1);
  m_DRM->AddProperty(plane, "CRTC_H", (static_cast<uint32_t>(destRect.Height()) + 1) & ~1);
}

void CVideoLayerBridgeDRMPRIME::UpdateVideoPlane()
{
  if (m_dvFallbackReleasePending)
    DestroyDvFallback();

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

  if (m_dvFallbackFbId != 0)
  {
    if (auto* vplane = m_DRM->GetVideoPlane())
    {
      m_DRM->AddProperty(vplane, "FB_ID", m_dvFallbackFbId);
      m_DRM->AddProperty(vplane, "CRTC_ID", m_DRM->GetCrtc()->GetCrtcId());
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
