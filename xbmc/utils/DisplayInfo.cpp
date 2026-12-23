/*
 *  Copyright (C) 2023 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#include "DisplayInfo.h"

#include <algorithm>

#include "utils/StringUtils.h"
#include "utils/log.h"

extern "C"
{
#include <libdisplay-info/cta.h>
#include <libdisplay-info/edid.h>
#include <libdisplay-info/info.h>
}

using namespace KODI;
using namespace UTILS;

void CDisplayInfo::DiInfoDeleter::operator()(di_info* p)
{
  di_info_destroy(p);
}

std::unique_ptr<CDisplayInfo> CDisplayInfo::Create(const std::vector<uint8_t>& edid)
{
  auto info = std::unique_ptr<CDisplayInfo>(new CDisplayInfo(edid));
  if (!info->IsValid())
    return {};

  info->Parse();

  info->LogInfo();

  return info;
}

CDisplayInfo::CDisplayInfo(const std::vector<uint8_t>& edid) : m_edid(edid)
{
  m_info.reset(di_info_parse_edid(edid.data(), edid.size()));
}

CDisplayInfo::~CDisplayInfo() = default;

bool CDisplayInfo::IsValid() const
{
  if (!m_info)
    return false;

  const char* error = di_info_get_failure_msg(m_info.get());
  if (error)
  {
    CLog::Log(LOGWARNING, "[display-info] EDID parser warnings:");
    CLog::Log(LOGWARNING, "[display-info] ----------------------------------------------");

    std::vector<std::string> lines = StringUtils::Split(error, "\n");

    for (const auto& line : lines)
    {
      CLog::Log(LOGWARNING, "[display-info] {}", line);
    }

    CLog::Log(LOGWARNING, "[display-info] ----------------------------------------------");
  }

  return true;
}

void CDisplayInfo::Parse()
{
  char* str = nullptr;

  str = di_info_get_make(m_info.get());
  m_make = str ? str : "unknown";
  free(str);

  str = di_info_get_model(m_info.get());
  m_model = str ? str : "unknown";
  free(str);

  ParseDolbyVision();

  const di_edid* edid = di_info_get_edid(m_info.get());

  const di_edid_ext* const* extensions = di_edid_get_extensions(edid);
  for (const di_edid_ext* extension = *extensions; extension != nullptr;
       extension = *(++extensions))
  {
    di_edid_ext_tag tag = di_edid_ext_get_tag(extension);

    switch (tag)
    {
      case DI_EDID_EXT_CEA:
      {
        const di_edid_cta* cta = di_edid_ext_get_cta(extension);

        const di_cta_data_block* const* blocks = di_edid_cta_get_data_blocks(cta);
        for (const di_cta_data_block* block = *blocks; block != nullptr; block = *(++blocks))
        {
          di_cta_data_block_tag cta_tag = di_cta_data_block_get_tag(block);

          switch (cta_tag)
          {
            case DI_CTA_DATA_BLOCK_COLORIMETRY:
            {
              m_colorimetry = di_cta_data_block_get_colorimetry(block);

              break;
            }
            case DI_CTA_DATA_BLOCK_HDR_STATIC_METADATA:
            {
              m_hdr_static_metadata = di_cta_data_block_get_hdr_static_metadata(block);

              break;
            }
            default:
              break;
          }
        }

        break;
      }
      default:
        break;
    }
  }
}

void CDisplayInfo::ParseDolbyVision()
{
  m_dolbyVision = false;
  if (m_edid.size() < 128 || m_edid[126] == 0)
    return;

  const size_t numExt = m_edid.size() / 128 - 1;
  const size_t extCount = std::min<size_t>(m_edid[126], numExt);
  for (size_t i = 0; i < extCount; ++i)
  {
    const size_t off = 128 * (i + 1);
    if (m_edid[off] != 0x02) // CTA-861 extension
      continue;

    const size_t dtdOffset = std::min<size_t>(m_edid[off + 2], 127);
    size_t pos = 4;
    while (pos < dtdOffset)
    {
      const uint8_t header = m_edid[off + pos];
      const size_t tag = header >> 5;
      const size_t len = header & 0x1f;
      if (pos + 1 + len > 128)
        break;

      // Extended tag 0x01 = Vendor-Specific Video Data Block; payload bytes
      // 1..3 hold the IEEE OUI little-endian. 46 D0 00 is Dolby's OUI and its
      // VSVDB is what tells a TV can decode a TV-Led Dolby Vision stream.
      if (tag == 7 && len >= 4 && m_edid[off + pos + 1] == 0x01 &&
          m_edid[off + pos + 2] == 0x46 && m_edid[off + pos + 3] == 0xD0 &&
          m_edid[off + pos + 4] == 0x00)
      {
        m_dolbyVision = true;
      }

      pos += 1 + len;
    }
  }
}

void CDisplayInfo::LogInfo() const
{
  CLog::Log(LOGINFO, "[display-info] make: '{}' model: '{}'", m_make, m_model);
  CLog::Log(LOGINFO, "[display-info] supports dolby vision (VSVDB): {}", m_dolbyVision);

  if (m_hdr_static_metadata)
  {
    CLog::Log(LOGINFO, "[display-info] supports hdr static metadata type1: {}",
              m_hdr_static_metadata->descriptors->type1);

    CLog::Log(LOGINFO, "[display-info] supported eotf:");
    CLog::Log(LOGINFO, "[display-info]   traditional sdr: {}",
              m_hdr_static_metadata->eotfs->traditional_sdr);
    CLog::Log(LOGINFO, "[display-info]   traditional hdr: {}",
              m_hdr_static_metadata->eotfs->traditional_hdr);
    CLog::Log(LOGINFO, "[display-info]   pq:              {}", m_hdr_static_metadata->eotfs->pq);
    CLog::Log(LOGINFO, "[display-info]   hlg:             {}", m_hdr_static_metadata->eotfs->hlg);

    CLog::Log(LOGINFO, "[display-info] luma min: '{}' avg: '{}' max: '{}'",
              m_hdr_static_metadata->desired_content_min_luminance,
              m_hdr_static_metadata->desired_content_max_frame_avg_luminance,
              m_hdr_static_metadata->desired_content_max_luminance);
  }

  if (m_colorimetry)
  {
    CLog::Log(LOGINFO, "[display-info] supported colorimetry:");
    CLog::Log(LOGINFO, "[display-info]   xvycc_601:   {}", m_colorimetry->xvycc_601);
    CLog::Log(LOGINFO, "[display-info]   xvycc_709:   {}", m_colorimetry->xvycc_709);
    CLog::Log(LOGINFO, "[display-info]   sycc_601:    {}", m_colorimetry->sycc_601);
    CLog::Log(LOGINFO, "[display-info]   opycc_601:   {}", m_colorimetry->opycc_601);
    CLog::Log(LOGINFO, "[display-info]   oprgb:       {}", m_colorimetry->oprgb);
    CLog::Log(LOGINFO, "[display-info]   bt2020_cycc: {}", m_colorimetry->bt2020_cycc);
    CLog::Log(LOGINFO, "[display-info]   bt2020_ycc:  {}", m_colorimetry->bt2020_ycc);
    CLog::Log(LOGINFO, "[display-info]   bt2020_rgb:  {}", m_colorimetry->bt2020_rgb);
    CLog::Log(LOGINFO, "[display-info]   st2113_rgb:  {}", m_colorimetry->st2113_rgb);
    CLog::Log(LOGINFO, "[display-info]   ictcp:       {}", m_colorimetry->ictcp);
  }
}

bool CDisplayInfo::SupportsHDRStaticMetadataType1() const
{
  if (!m_hdr_static_metadata)
    return false;

  return m_hdr_static_metadata->descriptors->type1;
}

bool CDisplayInfo::SupportsDolbyVision() const
{
  return m_dolbyVision;
}

float CDisplayInfo::GetMaxLuminance() const
{
  if (!m_hdr_static_metadata)
    return 0.0f;

  return m_hdr_static_metadata->desired_content_max_luminance;
}

bool CDisplayInfo::SupportsEOTF(Eotf eotf) const
{
  if (!m_hdr_static_metadata)
    return false;

  switch (eotf)
  {
    case Eotf::TRADITIONAL_SDR:
      return m_hdr_static_metadata->eotfs->traditional_sdr;
    case Eotf::TRADITIONAL_HDR:
      return m_hdr_static_metadata->eotfs->traditional_hdr;
    case Eotf::PQ:
      return m_hdr_static_metadata->eotfs->pq;
    case Eotf::HLG:
      return m_hdr_static_metadata->eotfs->hlg;
    default:
      return false;
  }
}

bool CDisplayInfo::SupportsColorimetry(Colorimetry colorimetry) const
{
  if (!m_colorimetry)
    return false;

  switch (colorimetry)
  {
    case Colorimetry::SMPTE_170M_YCC:
    case Colorimetry::BT709_YCC:
      return true; // baseline HDMI, all sinks support these
    case Colorimetry::XVYCC_601:
      return m_colorimetry->xvycc_601;
    case Colorimetry::XVYCC_709:
      return m_colorimetry->xvycc_709;
    case Colorimetry::SYCC_601:
      return m_colorimetry->sycc_601;
    case Colorimetry::OPYCC_601:
      return m_colorimetry->opycc_601;
    case Colorimetry::OPRGB:
      return m_colorimetry->oprgb;
    case Colorimetry::BT2020_CYCC:
      return m_colorimetry->bt2020_cycc;
    case Colorimetry::BT2020_YCC:
      return m_colorimetry->bt2020_ycc;
    case Colorimetry::BT2020_RGB:
      return m_colorimetry->bt2020_rgb;
    case Colorimetry::ST2113_RGB:
      return m_colorimetry->st2113_rgb;
    case Colorimetry::ICTCP:
      return m_colorimetry->ictcp;
    default:
      return false;
  }
}
