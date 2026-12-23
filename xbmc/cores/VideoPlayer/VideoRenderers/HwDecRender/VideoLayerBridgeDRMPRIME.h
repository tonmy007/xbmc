/*
 *  Copyright (C) 2018 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#pragma once

#include "cores/VideoPlayer/Buffers/DmaBufIdentityCache.h"
#include "cores/VideoPlayer/Interface/StreamInfo.h"
#include "windowing/gbm/VideoLayerBridge.h"

#include <memory>

#include <drm_mode.h>

namespace KODI
{
namespace WINDOWING
{
namespace GBM
{
class CDRMAtomic;
}
} // namespace WINDOWING
} // namespace KODI

class CVideoBufferDRMPRIME;

class CVideoLayerBridgeDRMPRIME : public KODI::WINDOWING::GBM::CVideoLayerBridge
{
public:
  CVideoLayerBridgeDRMPRIME(std::shared_ptr<KODI::WINDOWING::GBM::CDRMAtomic> drm);
  ~CVideoLayerBridgeDRMPRIME() override;
  void Disable() override;

  virtual void Configure(CVideoBufferDRMPRIME* buffer);
  virtual void SetVideoPlane(CVideoBufferDRMPRIME* buffer, const CRect& destRect);
  virtual void UpdateVideoPlane();

protected:
  std::shared_ptr<KODI::WINDOWING::GBM::CDRMAtomic> m_DRM;

private:
  void Acquire(CVideoBufferDRMPRIME* buffer, uint32_t fbId);
  void Release(CVideoBufferDRMPRIME* buffer);
  bool PrepareBuffer(CVideoBufferDRMPRIME* buffer);
  //! \brief Convert the buffer's descriptor to a framebuffer; 0 on failure.
  uint32_t CreateFramebuffer(CVideoBufferDRMPRIME* buffer);

  static constexpr size_t MAX_FB_CACHE = 32;

  struct DvTunnelState;
  bool RenderDvTunnelFrame(CVideoBufferDRMPRIME* buffer, const CRect& destRect);
  void OnDvGuiFrame(struct gbm_bo* bo, bool rendered);
  void DestroyDvTunnel();

  struct DvFallbackState;
  enum class DvFallbackPath : uint8_t
  {
    NONE,         //!< normal plane path (non-DV, TV-Led tunnel, or P7/P8 HDR10 base layer)
    HDR10,        //!< P5 IPT -> HDR10 (NV15)
    SDR,          //!< DV -> SDR tone map (NV12)
    HDR10_TO_SDR, //!< non-DV HDR10/HLG -> SDR tone map (NV12)
  };
  bool RenderDvFallbackFrame(CVideoBufferDRMPRIME* buffer,
                             uint32_t& fbId,
                             uint32_t& fbWidth,
                             uint32_t& fbHeight);
  void DestroyDvFallback();
  void ApplyVideoPlaneFb(uint32_t fbId, uint32_t width, uint32_t height, const CRect& destRect);
  DvFallbackPath m_dvFallbackPath{DvFallbackPath::NONE};
  uint32_t m_dvFallbackFbId{0};
  bool m_dvFallbackReleasePending{false};

  DRMPRIME::CDmaBufIdentityCache m_fbCache{MAX_FB_CACHE, "bridge-fb"};
  CVideoBufferDRMPRIME* m_buffer = nullptr;
  CVideoBufferDRMPRIME* m_prev_buffer = nullptr;
  uint32_t m_fb_id{0};
  uint32_t m_prev_fb_id{0};
  std::unique_ptr<DvTunnelState> m_dvTunnel;
  std::unique_ptr<DvFallbackState> m_dvFallback;
};
