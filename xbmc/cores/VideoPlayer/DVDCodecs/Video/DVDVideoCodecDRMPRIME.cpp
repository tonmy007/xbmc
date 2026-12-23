/*
 *  Copyright (C) 2017-2018 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#include "DVDVideoCodecDRMPRIME.h"

#include "ServiceBroker.h"
#include "cores/VideoPlayer/Buffers/VideoBufferDMA.h"
#include "cores/VideoPlayer/Buffers/VideoBufferDRMPRIME.h"
#include "cores/VideoPlayer/Buffers/VideoBufferPoolDMA.h"
#include "cores/VideoPlayer/DVDCodecs/DVDCodecs.h"
#include "cores/VideoPlayer/DVDCodecs/DVDFactoryCodec.h"
#include "settings/Settings.h"
#include "settings/SettingsComponent.h"
#include "settings/lib/Setting.h"
#include "threads/SingleLock.h"
#include "utils/CPUInfo.h"
#include "utils/StringUtils.h"
#include "utils/SystemInfo.h"
#include "utils/log.h"

#include <algorithm>
#include <cmath>

#if defined(HAVE_GBM)
#include "windowing/gbm/WinSystemGbm.h"
#endif

extern "C"
{
#include <libavcodec/avcodec.h>
#include <libavutil/dovi_meta.h>
#include <libavutil/error.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
}

namespace
{

constexpr const char* SETTING_VIDEOPLAYER_USEPRIMEDECODERFORHW{"videoplayer.useprimedecoderforhw"};

static void ReleaseBuffer(void* opaque, uint8_t* data)
{
  CVideoBufferDMA* buffer = static_cast<CVideoBufferDMA*>(opaque);
  buffer->Release();
}

static void AlignedSize(AVCodecContext* avctx, int& width, int& height)
{
  int w = width;
  int h = height;
  AVFrame picture;
  int unaligned;
  int stride_align[AV_NUM_DATA_POINTERS];

  avcodec_align_dimensions2(avctx, &w, &h, stride_align);

  do
  {
    // NOTE: do not align linesizes individually, this breaks e.g. assumptions
    // that linesize[0] == 2*linesize[1] in the MPEG-encoder for 4:2:2
    av_image_fill_linesizes(picture.linesize, avctx->pix_fmt, w);
    // increase alignment of w for next try (rhs gives the lowest bit set in w)
    w += w & ~(w - 1);

    unaligned = 0;
    for (int i = 0; i < 4; i++)
      unaligned |= picture.linesize[i] % stride_align[i];
  } while (unaligned);

  width = w;
  height = h;
}

bool SupportsDRM()
{
  AVHWDeviceType type = AV_HWDEVICE_TYPE_NONE;
  while ((type = av_hwdevice_iterate_types(type)) != AV_HWDEVICE_TYPE_NONE)
  {
    if (type == AV_HWDEVICE_TYPE_DRM)
      return true;
  }

  return false;
}

#if defined(HAVE_GBM)
const char* DvModeName(KODI::WINDOWING::GBM::DvOutputMode mode)
{
  switch (mode)
  {
    case KODI::WINDOWING::GBM::DvOutputMode::TV_TUNNEL:
      return "TV_TUNNEL";
    case KODI::WINDOWING::GBM::DvOutputMode::HDR10_FALLBACK:
      return "HDR10_FALLBACK";
    case KODI::WINDOWING::GBM::DvOutputMode::SDR_FALLBACK:
      return "SDR_FALLBACK";
    default:
      return "NORMAL";
  }
}

// ST2084 EOTF: input PQ code normalized [0,1], output nits.
double DvPqToNits(double pq)
{
  constexpr double m1 = 2610.0 / 16384.0;
  constexpr double m2 = 2523.0 / 32.0;
  constexpr double c1 = 3424.0 / 4096.0;
  constexpr double c2 = 2413.0 / 4096.0 * 32.0;
  constexpr double c3 = 2392.0 / 4096.0 * 32.0;
  if (pq <= 0.0)
    return 0.0;
  const double y = std::pow(pq, 1.0 / m2);
  const double num = std::max(0.0, y - c1);
  const double den = std::max(1e-12, c2 - c3 * y);
  return 10000.0 * std::pow(num / den, 1.0 / m1);
}

// Dolby P5/P8 HDR10 fallback metadata: RPU L6 first, then L1 max/avg PQ, then
// source_min/max_pq from the color metadata. Units: L6 max_luminance is nits,
// L6 min_luminance is 0.0001 nits; MaxCLL/MaxFALL are nits.
void FillDvHdr10Metadata(const AVDOVIMetadata* dovi,
                         AVMasteringDisplayMetadata& disp,
                         AVContentLightMetadata& light,
                         const char*& source)
{
  const AVDOVIDmData* l6 = av_dovi_find_level(dovi, 6);
  const AVDOVIDmData* l1 = av_dovi_find_level(dovi, 1);
  const AVDOVIColorMetadata* cm = av_dovi_get_color(dovi);

  double maxNits = 0.0;
  double minNits = 0.0001;
  double cllNits = 0.0;
  double fallNits = 0.0;
  if (l6 && l6->l6.max_luminance > 0)
  {
    maxNits = l6->l6.max_luminance;
    minNits = std::max(0.0001, l6->l6.min_luminance * 0.0001);
    cllNits = l6->l6.max_cll > 0 ? l6->l6.max_cll : maxNits;
    fallNits = l6->l6.max_fall > 0 ? l6->l6.max_fall : cllNits;
    source = "RPU_L6";
  }
  else if (l1 && l1->l1.max_pq > 0 && l1->l1.max_pq <= 4095)
  {
    maxNits = DvPqToNits(l1->l1.max_pq / 4095.0);
    minNits = l1->l1.min_pq > 0 ? std::max(0.0001, DvPqToNits(l1->l1.min_pq / 4095.0)) : 0.0001;
    cllNits = maxNits;
    fallNits = l1->l1.avg_pq > 0 ? DvPqToNits(l1->l1.avg_pq / 4095.0) : maxNits;
    source = "RPU_L1_approx";
  }
  else if (cm && cm->source_max_pq > 0 && cm->source_max_pq <= 4095)
  {
    maxNits = DvPqToNits(cm->source_max_pq / 4095.0);
    minNits = cm->source_min_pq > 0 ? std::max(0.0001, DvPqToNits(cm->source_min_pq / 4095.0))
                                    : 0.0001;
    cllNits = maxNits;
    fallNits = maxNits;
    source = "RPU_color";
  }
  else
  {
    maxNits = 1000.0;
    minNits = 0.0001;
    cllNits = 1000.0;
    fallNits = 400.0;
    source = "default";
  }

  maxNits = std::clamp(maxNits, 100.0, 10000.0);
  cllNits = std::clamp(cllNits, 1.0, 10000.0);
  fallNits = std::clamp(fallNits, 1.0, cllNits);
  const uint16_t maxCll = static_cast<uint16_t>(std::lround(cllNits));
  const uint16_t maxFall = static_cast<uint16_t>(std::lround(fallNits));

  disp = {};
  disp.display_primaries[0][0] = av_make_q(708, 1000);
  disp.display_primaries[0][1] = av_make_q(292, 1000);
  disp.display_primaries[1][0] = av_make_q(170, 1000);
  disp.display_primaries[1][1] = av_make_q(797, 1000);
  disp.display_primaries[2][0] = av_make_q(131, 1000);
  disp.display_primaries[2][1] = av_make_q(46, 1000);
  disp.white_point[0] = av_make_q(3127, 10000);
  disp.white_point[1] = av_make_q(3290, 10000);
  disp.max_luminance = av_make_q(static_cast<int>(std::lround(maxNits * 100.0)), 100);
  disp.min_luminance = av_make_q(static_cast<int>(std::lround(minNits * 10000.0)), 10000);
  disp.has_primaries = 1;
  disp.has_luminance = 1;

  light = {};
  light.MaxCLL = maxCll;
  light.MaxFALL = maxFall;
}
#endif

} // namespace

CDVDVideoCodecDRMPRIME::CDVDVideoCodecDRMPRIME(CProcessInfo& processInfo)
  : CDVDVideoCodec(processInfo)
{
  m_pFrame = av_frame_alloc();
  m_hwVideoBufferPool = std::make_shared<CVideoBufferPoolDRMPRIMEFFmpeg>();
}

CDVDVideoCodecDRMPRIME::~CDVDVideoCodecDRMPRIME()
{
  av_frame_free(&m_pFrame);
  avcodec_free_context(&m_pCodecContext);
  if (m_dvCaptureSizeOverride)
  {
    if (m_hadPrevCaptureSize)
      setenv("HISTB_V4L2REQUEST_MAX_CAPTURE_SIZE", m_prevCaptureSize.c_str(), 1);
    else
      unsetenv("HISTB_V4L2REQUEST_MAX_CAPTURE_SIZE");
    m_dvCaptureSizeOverride = false;
  }
}

std::unique_ptr<CDVDVideoCodec> CDVDVideoCodecDRMPRIME::Create(CProcessInfo& processInfo)
{
  if (CServiceBroker::GetSettingsComponent()->GetSettings()->GetBool(
          CSettings::SETTING_VIDEOPLAYER_USEPRIMEDECODER))
    return std::make_unique<CDVDVideoCodecDRMPRIME>(processInfo);

  return nullptr;
}

void CDVDVideoCodecDRMPRIME::Register()
{
  if (!SupportsDRM())
  {
    CLog::Log(LOGINFO, "CDVDVideoCodecDRMPRIME: FFMPEG has no libdrm support");
    return;
  }

  auto settingsComponent = CServiceBroker::GetSettingsComponent();
  if (!settingsComponent)
    return;

  auto settings = settingsComponent->GetSettings();
  if (!settings)
    return;

  auto setting = settings->GetSetting(CSettings::SETTING_VIDEOPLAYER_USEPRIMEDECODER);
  if (!setting)
  {
    CLog::Log(LOGERROR, "Failed to load setting for: {}",
              CSettings::SETTING_VIDEOPLAYER_USEPRIMEDECODER);
    return;
  }

  // DRM PRIME isn't supported on x86, so it's only offered there to turn it off
  const bool visible = CSysInfo::GetBuildTargetCpuFamily() != "x86" ||
                       settings->GetBool(CSettings::SETTING_VIDEOPLAYER_USEPRIMEDECODER);
  setting->SetVisible(visible);

  setting = settings->GetSetting(SETTING_VIDEOPLAYER_USEPRIMEDECODERFORHW);
  if (!setting)
  {
    CLog::Log(LOGERROR, "Failed to load setting for: {}", SETTING_VIDEOPLAYER_USEPRIMEDECODERFORHW);
    return;
  }

  setting->SetVisible(visible);

  CDVDFactoryCodec::RegisterHWVideoCodec("drm_prime", CDVDVideoCodecDRMPRIME::Create);
}

static bool IsSupportedHwFormat(const enum AVPixelFormat fmt)
{
  bool hw = CServiceBroker::GetSettingsComponent()->GetSettings()->GetBool(
      SETTING_VIDEOPLAYER_USEPRIMEDECODERFORHW);

  return fmt == AV_PIX_FMT_DRM_PRIME && hw;
}

static bool IsSupportedSwFormat(const enum AVPixelFormat fmt)
{
  return fmt == AV_PIX_FMT_YUV420P || fmt == AV_PIX_FMT_YUVJ420P || fmt == AV_PIX_FMT_YUV422P ||
         fmt == AV_PIX_FMT_YUVJ422P || fmt == AV_PIX_FMT_YUV444P || fmt == AV_PIX_FMT_YUVJ444P;
}

static const AVCodecHWConfig* FindHWConfig(const AVCodec* codec)
{
  if (!CServiceBroker::GetSettingsComponent()->GetSettings()->GetBool(
          SETTING_VIDEOPLAYER_USEPRIMEDECODERFORHW))
    return nullptr;

  const AVCodecHWConfig* config = nullptr;
  for (int n = 0; (config = avcodec_get_hw_config(codec, n)); n++)
  {
    if (!IsSupportedHwFormat(config->pix_fmt))
      continue;

    if ((config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) ||
        (config->methods & AV_CODEC_HW_CONFIG_METHOD_INTERNAL))
      return config;
  }

  return nullptr;
}

static const AVCodec* FindDecoder(CDVDStreamInfo& hints)
{
  const AVCodec* codec = nullptr;
  void* i = 0;

  if (!(hints.codecOptions & CODEC_FORCE_SOFTWARE))
    while ((codec = av_codec_iterate(&i)))
    {
      if (!av_codec_is_decoder(codec))
        continue;
      if (codec->id != hints.codec)
        continue;

      const AVCodecHWConfig* config = FindHWConfig(codec);
      if (config)
        return codec;
    }

  codec = avcodec_find_decoder(hints.codec);
  if (codec && (codec->capabilities & AV_CODEC_CAP_DR1) == AV_CODEC_CAP_DR1)
    return codec;

  return nullptr;
}

enum AVPixelFormat CDVDVideoCodecDRMPRIME::GetFormat(struct AVCodecContext*,
                                                     const enum AVPixelFormat* fmt)
{
  for (int n = 0; fmt[n] != AV_PIX_FMT_NONE; n++)
  {
    if (IsSupportedHwFormat(fmt[n]) || IsSupportedSwFormat(fmt[n]))
      return fmt[n];
  }

  std::vector<std::string> formats;
  for (int n = 0; fmt[n] != AV_PIX_FMT_NONE; n++)
  {
    formats.emplace_back(av_get_pix_fmt_name(fmt[n]));
  }
  CLog::Log(LOGERROR, "CDVDVideoCodecDRMPRIME::{} - no supported pixel formats: {}", __FUNCTION__,
            StringUtils::Join(formats, ", "));

  return AV_PIX_FMT_NONE;
}

int CDVDVideoCodecDRMPRIME::GetBuffer(struct AVCodecContext* avctx, AVFrame* frame, int flags)
{
  if (IsSupportedSwFormat(static_cast<AVPixelFormat>(frame->format)))
  {
    int width = frame->width;
    int height = frame->height;

    AlignedSize(avctx, width, height);

    int size;
    switch (avctx->pix_fmt)
    {
      case AV_PIX_FMT_YUV420P:
      case AV_PIX_FMT_YUVJ420P:
        size = width * height * 3 / 2;
        break;
      case AV_PIX_FMT_YUV422P:
      case AV_PIX_FMT_YUVJ422P:
        size = width * height * 2;
        break;
      case AV_PIX_FMT_YUV444P:
      case AV_PIX_FMT_YUVJ444P:
        size = width * height * 3;
        break;
      default:
        return -1;
    }

    CDVDVideoCodecDRMPRIME* ctx = static_cast<CDVDVideoCodecDRMPRIME*>(avctx->opaque);
    // no lock: ffmpeg serializes get_buffer2 even with frame threading, and the codec's
    // own accesses are safe because avcodec flush/free join the frame threads first
    if (!ctx->m_swVideoBufferPool || !ctx->m_swVideoBufferPool->IsCompatible(avctx->pix_fmt, size))
    {
      ctx->m_swVideoBufferPool = std::make_shared<CVideoBufferPoolDMA>();
      ctx->m_swVideoBufferPool->Configure(avctx->pix_fmt, size);
    }

    if (!ctx->m_swVideoBufferPool->IsConfigured())
      return -1;

    CVideoBufferDMA* buffer = ctx->m_swVideoBufferPool->Get();
    if (!buffer)
      return -1;

    frame->opaque = static_cast<void*>(buffer);
    frame->opaque_ref =
        av_buffer_create(nullptr, 0, ReleaseBuffer, frame->opaque, AV_BUFFER_FLAG_READONLY);

    buffer->Export(frame, width, height);
    buffer->SyncStart();

    return 0;
  }

  return avcodec_default_get_buffer2(avctx, frame, flags);
}

bool CDVDVideoCodecDRMPRIME::Open(CDVDStreamInfo& hints, CDVDCodecOptions& options)
{
  m_dvOutputMode = 0;
  m_dvSinkGeneration = 0;
  m_dvFallbackLogged = false;
  m_nonDvSdrFallback = false;
  m_nonDvModeResolved = false;
  m_hdrSdrFallbackLogged = false;
  const AVCodec* pCodec = FindDecoder(hints);
  if (!pCodec)
  {
    CLog::Log(LOGDEBUG, "CDVDVideoCodecDRMPRIME::{} - unable to find decoder for codec {}",
              __FUNCTION__, hints.codec);
    return false;
  }

  CLog::Log(LOGINFO, "CDVDVideoCodecDRMPRIME::{} - using decoder {}", __FUNCTION__,
            pCodec->long_name ? pCodec->long_name : pCodec->name);

  m_pCodecContext = avcodec_alloc_context3(pCodec);
  if (!m_pCodecContext)
    return false;

  m_hints = hints;

  const AVCodecHWConfig* pConfig = FindHWConfig(pCodec);
  if (pConfig && (pConfig->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX))
  {
    const char* type = av_hwdevice_get_type_name(pConfig->device_type);
    const char* device = nullptr;

    if (pConfig->device_type == AV_HWDEVICE_TYPE_DRM)
    {
      if (getenv("KODI_RENDER_NODE"))
        device = getenv("KODI_RENDER_NODE");

#if defined(HAVE_GBM)
      auto winSystem =
          dynamic_cast<KODI::WINDOWING::GBM::CWinSystemGbm*>(CServiceBroker::GetWinSystem());

      if (winSystem)
      {
        auto drm = winSystem->GetDrm();

        if (!drm)
          return false;

        if (!device)
          device = drm->GetRenderDevicePath();
      }
#endif

      //! @todo: fix with proper device when dma-hints wayland protocol works
      if (!device)
        device = "/dev/dri/renderD128";
    }

    CLog::Log(LOGDEBUG,
              "CDVDVideoCodecDRMPRIME::{} - creating {} hwdevice context using device: {}",
              __FUNCTION__, type ? type : "unknown", device ? device : "(null)");

    if (av_hwdevice_ctx_create(&m_pCodecContext->hw_device_ctx, pConfig->device_type,
                               device, nullptr, 0) < 0)
    {
      CLog::Log(
          LOGERROR,
          "CDVDVideoCodecDRMPRIME::{} - unable to create {} hwdevice context using device: {}",
          __FUNCTION__, type ? type : "unknown", device ? device : "(null)");
      avcodec_free_context(&m_pCodecContext);
      return false;
    }
  }

  m_pCodecContext->opaque = static_cast<void*>(this);
  m_pCodecContext->get_format = GetFormat;
  m_pCodecContext->get_buffer2 = GetBuffer;
  m_pCodecContext->codec_tag = hints.codec_tag;
  m_pCodecContext->coded_width = hints.width;
  m_pCodecContext->coded_height = hints.height;
  m_pCodecContext->bits_per_coded_sample = hints.bitsperpixel;
  m_pCodecContext->time_base.num = 1;
  m_pCodecContext->time_base.den = DVD_TIME_BASE;
  if (pConfig && pConfig->device_type == AV_HWDEVICE_TYPE_V4L2REQUEST)
  {
    m_pCodecContext->thread_count = 1;
#if defined(HAVE_GBM)
    if (hints.codec == AV_CODEC_ID_HEVC &&
        (hints.hdrType == StreamHdrType::HDR_TYPE_DOLBYVISION || hints.dovi.dv_profile != 0) &&
        getenv("KODI_DISABLE_HISTB_DV") == nullptr)
    {
      auto winSystem =
          dynamic_cast<KODI::WINDOWING::GBM::CWinSystemGbm*>(CServiceBroker::GetWinSystem());
      if (winSystem)
      {
        const auto mode = winSystem->GetDvOutputMode(true);
        m_dvOutputMode = static_cast<int>(mode);
        m_dvSinkGeneration = winSystem->GetDvSinkGeneration();
        CLog::Log(LOGINFO,
                  "CDVDVideoCodecDRMPRIME::{} - DV output mode={} sinkVSVDB={} dvProfile={}",
                  __FUNCTION__, DvModeName(mode), winSystem->SupportsDolbyVisionSink(),
                  static_cast<int>(hints.dovi.dv_profile));
        // TV-Led tunnel and software HDR10/SDR fallback both need the linear
        // NV15 capture; only a disabled/unrelated path skips it. The CRTC
        // property check belongs to the TV_TUNNEL decision inside
        // GetDvOutputMode(), not to the capture format choice.
        if (mode != KODI::WINDOWING::GBM::DvOutputMode::NORMAL)
        {
          const char* prev = getenv("HISTB_V4L2REQUEST_MAX_CAPTURE_SIZE");
          m_hadPrevCaptureSize = (prev != nullptr);
          if (prev)
            m_prevCaptureSize = prev;
          setenv("HISTB_V4L2REQUEST_MAX_CAPTURE_SIZE", "3840x2160", 1);
          m_dvCaptureSizeOverride = true;
          CLog::Log(
              LOGINFO,
              "CDVDVideoCodecDRMPRIME::{} - forcing linear NV15 capture for DV mode={}",
              __FUNCTION__, DvModeName(mode));
        }
      }
    }
    // Non-DV HDR10/HLG on an SDR sink: force linear NV15/P010 capture so the
    // bridge can software tone-map it. Normal HDR sinks keep their native path.
    if (hints.codec == AV_CODEC_ID_HEVC && hints.dovi.dv_profile == 0 &&
        (hints.hdrType == StreamHdrType::HDR_TYPE_HDR10 ||
         hints.hdrType == StreamHdrType::HDR_TYPE_HDR10PLUS ||
         hints.hdrType == StreamHdrType::HDR_TYPE_HLG))
    {
      auto winSystem =
          dynamic_cast<KODI::WINDOWING::GBM::CWinSystemGbm*>(CServiceBroker::GetWinSystem());
      if (winSystem)
      {
        const auto mode = winSystem->GetDvOutputMode(true);
        m_dvSinkGeneration = winSystem->GetDvSinkGeneration();
        m_nonDvModeResolved = true;
        m_nonDvSdrFallback = (mode == KODI::WINDOWING::GBM::DvOutputMode::SDR_FALLBACK);
        CLog::Log(LOGINFO,
                  "CDVDVideoCodecDRMPRIME::{} - non-DV HDR source output mode={} sinkVSVDB={} "
                  "hdrType={} sdrFallback={}",
                  __FUNCTION__, DvModeName(mode), winSystem->SupportsDolbyVisionSink(),
                  static_cast<int>(hints.hdrType), m_nonDvSdrFallback);
        if (m_nonDvSdrFallback)
        {
          const char* prev = getenv("HISTB_V4L2REQUEST_MAX_CAPTURE_SIZE");
          m_hadPrevCaptureSize = (prev != nullptr);
          if (prev)
            m_prevCaptureSize = prev;
          setenv("HISTB_V4L2REQUEST_MAX_CAPTURE_SIZE", "3840x2160", 1);
          m_dvCaptureSizeOverride = true;
          CLog::Log(LOGINFO,
                    "CDVDVideoCodecDRMPRIME::{} - forcing linear NV15/P010 capture for non-DV "
                    "HDR10/HLG -> SDR fallback",
                    __FUNCTION__);
        }
      }
    }
#endif
  }
  else
    m_pCodecContext->thread_count = CServiceBroker::GetCPUInfo()->GetCPUCount();

  if (hints.extradata)
  {
    m_pCodecContext->extradata =
        static_cast<uint8_t*>(av_mallocz(hints.extradata.GetSize() + AV_INPUT_BUFFER_PADDING_SIZE));
    if (m_pCodecContext->extradata)
    {
      m_pCodecContext->extradata_size = hints.extradata.GetSize();
      memcpy(m_pCodecContext->extradata, hints.extradata.GetData(), hints.extradata.GetSize());
    }
  }

  for (auto&& option : options.m_keys)
    av_opt_set(m_pCodecContext, option.m_name.c_str(), option.m_value.c_str(), 0);

  if (avcodec_open2(m_pCodecContext, pCodec, nullptr) < 0)
  {
    CLog::Log(LOGINFO, "CDVDVideoCodecDRMPRIME::{} - unable to open codec", __FUNCTION__);
    avcodec_free_context(&m_pCodecContext);
    if (hints.codecOptions & CODEC_FORCE_SOFTWARE)
      return false;

    hints.codecOptions |= CODEC_FORCE_SOFTWARE;
    return Open(hints, options);
  }

  UpdateProcessInfo(m_pCodecContext, AV_PIX_FMT_NONE);
  m_processInfo.SetVideoDeintMethod("none");
  m_processInfo.SetVideoDAR(hints.aspect);

  return true;
}

void CDVDVideoCodecDRMPRIME::UpdateProcessInfo(struct AVCodecContext* avctx,
                                               const enum AVPixelFormat pix_fmt)
{
  m_reportedPixelFormat = pix_fmt;
  const char* pixFmtName = av_get_pix_fmt_name(pix_fmt);
  m_processInfo.SetVideoPixelFormat(pixFmtName ? pixFmtName : "");

  if (avctx->codec && avctx->codec->name)
    m_name = std::string("ff-") + avctx->codec->name;
  else
    m_name = "ffmpeg";

  m_processInfo.SetVideoDecoderName(m_name + "-drm_prime", pix_fmt == AV_PIX_FMT_DRM_PRIME);
}

bool CDVDVideoCodecDRMPRIME::AddData(const DemuxPacket& packet)
{
  if (!m_pCodecContext)
    return true;

  if (!packet.pData)
    return true;

  AVPacket* avpkt = av_packet_alloc();
  if (!avpkt)
  {
    CLog::Log(LOGERROR, "CDVDVideoCodecDRMPRIME::{} - av_packet_alloc failed: {}", __FUNCTION__,
              strerror(errno));
    return false;
  }

  avpkt->data = packet.pData;
  avpkt->size = packet.iSize;
  avpkt->dts = (packet.dts == DVD_NOPTS_VALUE)
                   ? AV_NOPTS_VALUE
                   : static_cast<int64_t>(packet.dts / DVD_TIME_BASE * AV_TIME_BASE);
  avpkt->pts = (packet.pts == DVD_NOPTS_VALUE)
                   ? AV_NOPTS_VALUE
                   : static_cast<int64_t>(packet.pts / DVD_TIME_BASE * AV_TIME_BASE);
  avpkt->side_data = static_cast<AVPacketSideData*>(packet.pSideData);
  avpkt->side_data_elems = packet.iSideDataElems;

  int ret = avcodec_send_packet(m_pCodecContext, avpkt);

  //! @todo: properly handle avpkt side_data. this works around our improper use of the side_data
  // as we pass pointers to ffmpeg allocated memory for the side_data. we should really be allocating
  // and storing our own AVPacket. This will require some extensive changes.
  av_buffer_unref(&avpkt->buf);
  av_free(avpkt);

  if (ret == AVERROR(EAGAIN))
    return false;
  else if (ret)
  {
    char err[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(ret, err, AV_ERROR_MAX_STRING_SIZE);
    CLog::Log(LOGERROR, "CDVDVideoCodecDRMPRIME::{} - send packet failed: {} ({})", __FUNCTION__,
              err, ret);
    if (ret != AVERROR_EOF && ret != AVERROR_INVALIDDATA)
      return false;
  }

  return true;
}

void CDVDVideoCodecDRMPRIME::Reset()
{
  if (!m_pCodecContext)
    return;

  Drain();

  do
  {
    int ret = avcodec_receive_frame(m_pCodecContext, m_pFrame);
    if (ret == AVERROR_EOF)
      break;
    else if (ret)
    {
      char err[AV_ERROR_MAX_STRING_SIZE] = {};
      av_strerror(ret, err, AV_ERROR_MAX_STRING_SIZE);
      CLog::Log(LOGERROR, "CDVDVideoCodecDRMPRIME::{} - receive frame failed: {} ({})",
                __FUNCTION__, err, ret);
      break;
    }
    else
      av_frame_unref(m_pFrame);
  } while (true);

  CLog::Log(LOGDEBUG, "CDVDVideoCodecDRMPRIME::{} - flush buffers", __FUNCTION__);
  avcodec_flush_buffers(m_pCodecContext);
}

void CDVDVideoCodecDRMPRIME::Drain()
{
  AVPacket* avpkt = av_packet_alloc();
  if (!avpkt)
  {
    CLog::Log(LOGERROR, "CDVDVideoCodecDRMPRIME::{} - av_packet_alloc failed: {}", __FUNCTION__,
              strerror(errno));
    return;
  }

  avpkt->data = nullptr;
  avpkt->size = 0;

  int ret = avcodec_send_packet(m_pCodecContext, avpkt);
  if (ret && ret != AVERROR_EOF)
  {
    char err[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(ret, err, AV_ERROR_MAX_STRING_SIZE);
    CLog::Log(LOGERROR, "CDVDVideoCodecDRMPRIME::{} - send packet failed: {} ({})", __FUNCTION__,
              err, ret);
  }

  av_packet_free(&avpkt);
}

void CDVDVideoCodecDRMPRIME::SetPictureParams(VideoPicture* pVideoPicture)
{
  pVideoPicture->iWidth = m_pFrame->width;
  pVideoPicture->iHeight = m_pFrame->height;

  double aspect_ratio = 0;
  AVRational pixel_aspect = m_pFrame->sample_aspect_ratio;
  if (pixel_aspect.num)
    aspect_ratio = av_q2d(pixel_aspect) * pVideoPicture->iWidth / pVideoPicture->iHeight;

  if (aspect_ratio <= 0.0)
    aspect_ratio =
        static_cast<double>(pVideoPicture->iWidth) / static_cast<double>(pVideoPicture->iHeight);

  if (m_DAR != aspect_ratio)
  {
    m_DAR = aspect_ratio;
    m_processInfo.SetVideoDAR(static_cast<float>(m_DAR));
  }

  pVideoPicture->iDisplayWidth = static_cast<int>(lrint(pVideoPicture->iHeight * aspect_ratio));
  pVideoPicture->iDisplayHeight = pVideoPicture->iHeight;
  if (pVideoPicture->iDisplayWidth > pVideoPicture->iWidth)
  {
    pVideoPicture->iDisplayWidth = pVideoPicture->iWidth;
    pVideoPicture->iDisplayHeight = static_cast<int>(lrint(pVideoPicture->iWidth / aspect_ratio));
  }

  pVideoPicture->color_range =
      m_pFrame->color_range == AVCOL_RANGE_JPEG || m_pFrame->format == AV_PIX_FMT_YUVJ420P ||
      m_pFrame->format == AV_PIX_FMT_YUVJ422P || m_pFrame->format == AV_PIX_FMT_YUVJ444P ||
      m_hints.colorRange == AVCOL_RANGE_JPEG;
  pVideoPicture->color_primaries = m_pFrame->color_primaries == AVCOL_PRI_UNSPECIFIED
                                       ? m_hints.colorPrimaries
                                       : m_pFrame->color_primaries;
  pVideoPicture->color_transfer = m_pFrame->color_trc == AVCOL_TRC_UNSPECIFIED
                                      ? m_hints.colorTransferCharacteristic
                                      : m_pFrame->color_trc;
  pVideoPicture->color_space =
      m_pFrame->colorspace == AVCOL_SPC_UNSPECIFIED ? m_hints.colorSpace : m_pFrame->colorspace;
  pVideoPicture->chroma_position = m_pFrame->chroma_location;

  pVideoPicture->colorBits = 8;
  if (m_pCodecContext->codec_id == AV_CODEC_ID_HEVC &&
      m_pCodecContext->profile == AV_PROFILE_HEVC_MAIN_10)
    pVideoPicture->colorBits = 10;
  else if (m_pCodecContext->codec_id == AV_CODEC_ID_H264 &&
           (m_pCodecContext->profile == AV_PROFILE_H264_HIGH_10 ||
            m_pCodecContext->profile == AV_PROFILE_H264_HIGH_10_INTRA))
    pVideoPicture->colorBits = 10;

  pVideoPicture->hdrType = m_hints.hdrType;
  pVideoPicture->hdrTypeAlt = StreamHdrType::HDR_TYPE_NONE;
  pVideoPicture->hdrToSdrFallback = false;
  pVideoPicture->hdrToSdrHlg = false;

  const AVFrameSideData* doviSd =
      av_frame_get_side_data(m_pFrame, AV_FRAME_DATA_DOVI_METADATA);
  const AVDOVIMetadata* dovi =
      (doviSd && doviSd->data) ? reinterpret_cast<const AVDOVIMetadata*>(doviSd->data) : nullptr;
  if (doviSd)
    pVideoPicture->hdrType = StreamHdrType::HDR_TYPE_DOLBYVISION;

  // Classify the source before any sink-specific hdrType rewrite below. The bridge
  // uses this to route the stream once per Configure(), so non-DV frames never pay
  // for DV probing.
  if (pVideoPicture->hdrType == StreamHdrType::HDR_TYPE_DOLBYVISION ||
      m_hints.dovi.dv_profile != 0)
    pVideoPicture->dvSource = ClassifyDvSource(dovi, m_hints.dovi.dv_profile);
  else
    pVideoPicture->dvSource = DvSourceType::NONE;

  if (pVideoPicture->hdrType == StreamHdrType::HDR_TYPE_HDR10 ||
      pVideoPicture->hdrType == StreamHdrType::HDR_TYPE_DOLBYVISION)
  {
    AVFrameSideData* sd = av_frame_get_side_data(m_pFrame, AV_FRAME_DATA_DYNAMIC_HDR_PLUS);
    if (sd)
    {
      if (pVideoPicture->hdrType == StreamHdrType::HDR_TYPE_HDR10)
        pVideoPicture->hdrType = StreamHdrType::HDR_TYPE_HDR10PLUS;
      else
        pVideoPicture->hdrTypeAlt = StreamHdrType::HDR_TYPE_HDR10PLUS;
    }
  }

  pVideoPicture->hasDisplayMetadata = false;
  AVFrameSideData* sd = av_frame_get_side_data(m_pFrame, AV_FRAME_DATA_MASTERING_DISPLAY_METADATA);
  if (sd)
  {
    pVideoPicture->displayMetadata = *reinterpret_cast<AVMasteringDisplayMetadata*>(sd->data);
    pVideoPicture->hasDisplayMetadata = true;
  }
  else if (m_hints.masteringMetadata)
  {
    pVideoPicture->displayMetadata = *m_hints.masteringMetadata.get();
    pVideoPicture->hasDisplayMetadata = true;
  }

  pVideoPicture->hasLightMetadata = false;
  sd = av_frame_get_side_data(m_pFrame, AV_FRAME_DATA_CONTENT_LIGHT_LEVEL);
  if (sd)
  {
    pVideoPicture->lightMetadata = *reinterpret_cast<AVContentLightMetadata*>(sd->data);
    pVideoPicture->hasLightMetadata = true;
  }
  else if (m_hints.contentLightMetadata)
  {
    pVideoPicture->lightMetadata = *m_hints.contentLightMetadata.get();
    pVideoPicture->hasLightMetadata = true;
  }

#if defined(HAVE_GBM)
  // Non-DV HDR10/HLG -> SDR on an SDR sink: rewrite the picture to SDR/BT.709 so
  // SetHDR/SetColorimetry and the plane properties describe the NV12 frame the
  // bridge will produce, while keeping the source HDR metadata for tone mapping.
  if (pVideoPicture->dvSource == DvSourceType::NONE && m_nonDvModeResolved)
  {
    const bool isHdrSource =
        pVideoPicture->colorBits >= 10 &&
        (pVideoPicture->hdrType == StreamHdrType::HDR_TYPE_HDR10 ||
         pVideoPicture->hdrType == StreamHdrType::HDR_TYPE_HDR10PLUS ||
         pVideoPicture->hdrType == StreamHdrType::HDR_TYPE_HLG);
    if (isHdrSource)
    {
      if (auto* winSystem =
              dynamic_cast<KODI::WINDOWING::GBM::CWinSystemGbm*>(CServiceBroker::GetWinSystem()))
      {
        const uint32_t sinkGeneration = winSystem->GetDvSinkGeneration();
        if (sinkGeneration != m_dvSinkGeneration)
        {
          m_dvSinkGeneration = sinkGeneration;
          const bool fallback =
              winSystem->GetDvOutputMode(false) ==
              KODI::WINDOWING::GBM::DvOutputMode::SDR_FALLBACK;
          if (fallback != m_nonDvSdrFallback)
          {
            CLog::Log(LOGINFO,
                      "CDVDVideoCodecDRMPRIME::{} - non-DV HDR SDR fallback changed on sink "
                      "update: {}",
                      __FUNCTION__, fallback ? "on" : "off");
            m_nonDvSdrFallback = fallback;
          }
        }
      }
      if (m_nonDvSdrFallback)
      {
        const auto sourceHdr = pVideoPicture->hdrType;
        pVideoPicture->hdrToSdrFallback = true;
        pVideoPicture->hdrToSdrHlg =
            sourceHdr == StreamHdrType::HDR_TYPE_HLG ||
            pVideoPicture->color_transfer == AVCOL_TRC_ARIB_STD_B67;
        pVideoPicture->hdrType = StreamHdrType::HDR_TYPE_NONE;
        pVideoPicture->hdrTypeAlt = StreamHdrType::HDR_TYPE_NONE;
        pVideoPicture->color_transfer = AVCOL_TRC_BT709;
        pVideoPicture->color_primaries = AVCOL_PRI_BT709;
        pVideoPicture->color_space = AVCOL_SPC_BT709;
        pVideoPicture->color_range = false;
        pVideoPicture->colorBits = 8;
        if (!m_hdrSdrFallbackLogged)
        {
          CLog::Log(LOGINFO,
                    "CDVDVideoCodecDRMPRIME::{} - non-DV HDR->SDR fallback mode=SDR_FALLBACK "
                    "sourceHdr={} hlg={}",
                    __FUNCTION__, static_cast<int>(sourceHdr), pVideoPicture->hdrToSdrHlg);
          m_hdrSdrFallbackLogged = true;
        }
      }
    }
  }

  // CoreELEC re-evaluates its DV output mode when the sink changes. Track the
  // WinSystem EDID generation (bumped by SetHDR/SetColorimetry on HPD) and
  // refresh the cached routing for DV streams only; non-DV frames never pay
  // for this check beyond the dvSource enum comparison.
  if (pVideoPicture->dvSource != DvSourceType::NONE)
  {
    if (auto* winSystem =
            dynamic_cast<KODI::WINDOWING::GBM::CWinSystemGbm*>(CServiceBroker::GetWinSystem()))
    {
      const uint32_t sinkGeneration = winSystem->GetDvSinkGeneration();
      if (sinkGeneration != m_dvSinkGeneration)
      {
        m_dvSinkGeneration = sinkGeneration;
        const auto refreshed = winSystem->GetDvOutputMode(false);
        if (static_cast<int>(refreshed) != m_dvOutputMode)
        {
          m_dvOutputMode = static_cast<int>(refreshed);
          CLog::Log(LOGINFO,
                    "CDVDVideoCodecDRMPRIME::{} - DV output mode changed on sink update mode={} "
                    "sinkVSVDB={}",
                    __FUNCTION__, DvModeName(refreshed), winSystem->SupportsDolbyVisionSink());
        }
      }
    }
  }

  if (pVideoPicture->hdrType == StreamHdrType::HDR_TYPE_DOLBYVISION)
  {
    const auto mode = static_cast<KODI::WINDOWING::GBM::DvOutputMode>(m_dvOutputMode);
    if (mode == KODI::WINDOWING::GBM::DvOutputMode::HDR10_FALLBACK ||
        mode == KODI::WINDOWING::GBM::DvOutputMode::SDR_FALLBACK)
    {
      const bool isP5 =
          ClassifyDvSource(dovi, m_hints.dovi.dv_profile) == DvSourceType::IPT;
      const char* metaSource = "container";
      if (mode == KODI::WINDOWING::GBM::DvOutputMode::HDR10_FALLBACK)
      {
        pVideoPicture->hdrType = StreamHdrType::HDR_TYPE_HDR10;
        pVideoPicture->hdrTypeAlt = StreamHdrType::HDR_TYPE_NONE;
        // P5 has no HDR10 base layer, so its transfer is always PQ; for P8/P7
        // keep a container signalled HLG/PQ, defaulting unspecified to PQ.
        if (isP5 || pVideoPicture->color_transfer == AVCOL_TRC_UNSPECIFIED)
          pVideoPicture->color_transfer = AVCOL_TRC_SMPTE2084;
        pVideoPicture->color_primaries = AVCOL_PRI_BT2020;
        pVideoPicture->color_space = AVCOL_SPC_BT2020_NCL;
        pVideoPicture->color_range = false;
        pVideoPicture->colorBits = 10;
        if ((!pVideoPicture->hasDisplayMetadata || !pVideoPicture->hasLightMetadata) && dovi)
        {
          AVMasteringDisplayMetadata disp = {};
          AVContentLightMetadata light = {};
          FillDvHdr10Metadata(dovi, disp, light, metaSource);
          if (!pVideoPicture->hasDisplayMetadata)
          {
            pVideoPicture->displayMetadata = disp;
            pVideoPicture->hasDisplayMetadata = true;
          }
          if (!pVideoPicture->hasLightMetadata)
          {
            pVideoPicture->lightMetadata = light;
            pVideoPicture->hasLightMetadata = true;
          }
        }
        else if (pVideoPicture->hasDisplayMetadata && pVideoPicture->hasLightMetadata)
          metaSource = "container";
        else
          metaSource = "none";
      }
      else
      {
        pVideoPicture->hdrType = StreamHdrType::HDR_TYPE_NONE;
        pVideoPicture->hdrTypeAlt = StreamHdrType::HDR_TYPE_NONE;
        pVideoPicture->color_transfer = AVCOL_TRC_BT709;
        pVideoPicture->color_primaries = AVCOL_PRI_BT709;
        pVideoPicture->color_space = AVCOL_SPC_BT709;
        pVideoPicture->color_range = false;
        pVideoPicture->colorBits = 8;
        pVideoPicture->hasDisplayMetadata = false;
        pVideoPicture->hasLightMetadata = false;
        metaSource = "none";
      }

      if (!m_dvFallbackLogged)
      {
        CLog::Log(LOGINFO,
                  "CDVDVideoCodecDRMPRIME::{} - DV fallback mode={} profile={} P5={} metadata={}",
                  __FUNCTION__, DvModeName(mode),
                  static_cast<int>(m_hints.dovi.dv_profile), isP5, metaSource);
        m_dvFallbackLogged = true;
      }
    }
  }
#endif

  pVideoPicture->iRepeatPicture = 0;
  pVideoPicture->iFlags = 0;
  pVideoPicture->iFlags |= m_pFrame->flags & AV_FRAME_FLAG_INTERLACED ? DVP_FLAG_INTERLACED : 0;
  pVideoPicture->iFlags |=
      m_pFrame->flags & AV_FRAME_FLAG_TOP_FIELD_FIRST ? DVP_FLAG_TOP_FIELD_FIRST : 0;
  pVideoPicture->iFlags |= m_pFrame->data[0] ? 0 : DVP_FLAG_DROPPED;

  if (m_codecControlFlags & DVD_CODEC_CTRL_DROP)
  {
    pVideoPicture->iFlags |= DVP_FLAG_DROPPED;
  }

  int64_t pts = m_pFrame->best_effort_timestamp;
  pVideoPicture->pts = (pts == AV_NOPTS_VALUE)
                           ? DVD_NOPTS_VALUE
                           : static_cast<double>(pts) * DVD_TIME_BASE / AV_TIME_BASE;
  pVideoPicture->dts = DVD_NOPTS_VALUE;
}

CDVDVideoCodec::VCReturn CDVDVideoCodecDRMPRIME::GetPicture(VideoPicture* pVideoPicture)
{
  if (m_codecControlFlags & DVD_CODEC_CTRL_DRAIN)
    Drain();

  int ret = avcodec_receive_frame(m_pCodecContext, m_pFrame);
  if (ret == AVERROR(EAGAIN))
    return VC_BUFFER;
  else if (ret == AVERROR_EOF)
  {
    if (m_codecControlFlags & DVD_CODEC_CTRL_DRAIN)
    {
      CLog::Log(LOGDEBUG, "CDVDVideoCodecDRMPRIME::{} - flush buffers", __FUNCTION__);
      avcodec_flush_buffers(m_pCodecContext);
      SetCodecControl(m_codecControlFlags & ~DVD_CODEC_CTRL_DRAIN);
    }
    return VC_EOF;
  }
  else if (ret)
  {
    char err[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(ret, err, AV_ERROR_MAX_STRING_SIZE);
    CLog::Log(LOGERROR, "CDVDVideoCodecDRMPRIME::{} - receive frame failed: {} ({})", __FUNCTION__,
              err, ret);
    return VC_ERROR;
  }

  const auto pixelFormat = static_cast<AVPixelFormat>(m_pFrame->format);
  if (pixelFormat != m_reportedPixelFormat)
    UpdateProcessInfo(m_pCodecContext, pixelFormat);

  // v4l2m2m can reconfigure its capture queue without another GetFormat callback.
  int piWidth, piHeight;
  m_processInfo.GetVideoDimensions(piWidth, piHeight);
  if (m_pFrame->width != piWidth || m_pFrame->height != piHeight)
    m_processInfo.SetVideoDimensions(m_pFrame->width, m_pFrame->height);

  SetPictureParams(pVideoPicture);

  if (pVideoPicture->videoBuffer)
  {
    pVideoPicture->videoBuffer->Release();
    pVideoPicture->videoBuffer = nullptr;
  }

  if (IsSupportedHwFormat(pixelFormat))
  {
    CVideoBufferDRMPRIMEFFmpeg* buffer = m_hwVideoBufferPool->Get();
    buffer->SetPictureParams(*pVideoPicture);
    buffer->SetRef(m_pFrame);
    pVideoPicture->videoBuffer = buffer;
  }
  else if (m_pFrame->opaque)
  {
    CVideoBufferDMA* buffer = static_cast<CVideoBufferDMA*>(m_pFrame->opaque);
    buffer->SetPictureParams(*pVideoPicture);
    buffer->Acquire();
    buffer->SyncEnd();
    buffer->SetDimensions(m_pFrame->width, m_pFrame->height);

    pVideoPicture->videoBuffer = buffer;
    av_frame_unref(m_pFrame);
  }

  if (!pVideoPicture->videoBuffer)
  {
    CLog::Log(LOGERROR, "CDVDVideoCodecDRMPRIME::{} - videoBuffer:nullptr format:{}", __FUNCTION__,
              av_get_pix_fmt_name(static_cast<AVPixelFormat>(m_pFrame->format)));
    av_frame_unref(m_pFrame);
    return VC_ERROR;
  }

  return VC_PICTURE;
}

void CDVDVideoCodecDRMPRIME::SetCodecControl(int flags)
{
  m_codecControlFlags = flags;

  if (m_pCodecContext)
  {
    if ((flags & DVD_CODEC_CTRL_DROP_ANY) != 0)
    {
      m_pCodecContext->skip_frame = AVDISCARD_NONREF;
      m_pCodecContext->skip_idct = AVDISCARD_NONREF;
      m_pCodecContext->skip_loop_filter = AVDISCARD_NONREF;
    }
    else
    {
      m_pCodecContext->skip_frame = AVDISCARD_DEFAULT;
      m_pCodecContext->skip_idct = AVDISCARD_DEFAULT;
      m_pCodecContext->skip_loop_filter = AVDISCARD_DEFAULT;
    }
  }
}
