/*
 *  Copyright (C) 2026 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#pragma once

#include <cstdint>

extern "C"
{
#include <libavutil/dovi_meta.h>
}

//! Source-side Dolby Vision classification, kept on VideoPicture independent of the output
//! hdrType selected for the sink.  This lets the whole playback pipeline decide once per stream
//! whether DV needs TV-Led tunneling, software tone mapping, or plain HDR10/SDR output.
enum class DvSourceType : uint8_t
{
  NONE = 0,        //!< not a Dolby Vision source
  BASE_COMPATIBLE, //!< P7/P8 with an HDR10/HLG compatible base layer
  IPT,             //!< P5: IPT colour, must be converted in software for non-DV sinks
};

inline DvSourceType ClassifyDvSource(const AVDOVIMetadata* dovi, int dvProfile)
{
  if (dovi == nullptr && dvProfile == 0)
    return DvSourceType::NONE;
  if (dvProfile == 5)
    return DvSourceType::IPT;
  if (dovi != nullptr)
  {
    const AVDOVIColorMetadata* color = av_dovi_get_color(dovi);
    const AVDOVIRpuDataHeader* header = av_dovi_get_header(dovi);
    if ((color && color->signal_color_space == 2) ||
        (header && header->vdr_rpu_profile == 0 && header->bl_video_full_range_flag))
      return DvSourceType::IPT;
  }
  return DvSourceType::BASE_COMPATIBLE;
}
