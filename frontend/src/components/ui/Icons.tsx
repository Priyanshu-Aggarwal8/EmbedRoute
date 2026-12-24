import type { CSSProperties } from 'react';
import AltRouteRoundedIcon from '@mui/icons-material/AltRouteRounded';
import ArrowForwardRoundedIcon from '@mui/icons-material/ArrowForwardRounded';
import BoltRoundedIcon from '@mui/icons-material/BoltRounded';
import CancelRoundedIcon from '@mui/icons-material/CancelRounded';
import CenterFocusStrongRoundedIcon from '@mui/icons-material/CenterFocusStrongRounded';
import CheckCircleRoundedIcon from '@mui/icons-material/CheckCircleRounded';
import CheckRoundedIcon from '@mui/icons-material/CheckRounded';
import CloseRoundedIcon from '@mui/icons-material/CloseRounded';
import ContentCopyRoundedIcon from '@mui/icons-material/ContentCopyRounded';
import DarkModeRoundedIcon from '@mui/icons-material/DarkModeRounded';
import DeleteOutlineRoundedIcon from '@mui/icons-material/DeleteOutlineRounded';
import DnsRoundedIcon from '@mui/icons-material/DnsRounded';
import DownloadRoundedIcon from '@mui/icons-material/DownloadRounded';
import HubRoundedIcon from '@mui/icons-material/HubRounded';
import ImageSearchRoundedIcon from '@mui/icons-material/ImageSearchRounded';
import KeyRoundedIcon from '@mui/icons-material/KeyRounded';
import LayersRoundedIcon from '@mui/icons-material/LayersRounded';
import LeaderboardRoundedIcon from '@mui/icons-material/LeaderboardRounded';
import LightModeRoundedIcon from '@mui/icons-material/LightModeRounded';
import MemoryRoundedIcon from '@mui/icons-material/MemoryRounded';
import MenuRoundedIcon from '@mui/icons-material/MenuRounded';
import MonitorHeartRoundedIcon from '@mui/icons-material/MonitorHeartRounded';
import NorthEastRoundedIcon from '@mui/icons-material/NorthEastRounded';
import PlayArrowRoundedIcon from '@mui/icons-material/PlayArrowRounded';
import QueryStatsRoundedIcon from '@mui/icons-material/QueryStatsRounded';
import RefreshRoundedIcon from '@mui/icons-material/RefreshRounded';
import SearchRoundedIcon from '@mui/icons-material/SearchRounded';
import SendRoundedIcon from '@mui/icons-material/SendRounded';
import SpaceDashboardRoundedIcon from '@mui/icons-material/SpaceDashboardRounded';
import TerminalRoundedIcon from '@mui/icons-material/TerminalRounded';
import TuneRoundedIcon from '@mui/icons-material/TuneRounded';
import VerifiedRoundedIcon from '@mui/icons-material/VerifiedRounded';
import VerifiedUserRoundedIcon from '@mui/icons-material/VerifiedUserRounded';
import type { SvgIconProps } from '@mui/material/SvgIcon';
import { cn } from '@/lib/utils';

export type IconComponent = React.ComponentType<{
  readonly className?: string;
  readonly style?: CSSProperties;
}>;

function wrapMuiIcon(MuiIcon: React.ComponentType<SvgIconProps>): IconComponent {
  return function WrappedMuiIcon({ className, style }) {
    return (
      <span
        aria-hidden="true"
        style={style}
        className={cn('inline-flex shrink-0 items-center justify-center leading-none', className)}
      >
        <MuiIcon fontSize="inherit" sx={{ width: '100%', height: '100%' }} />
      </span>
    );
  };
}

export const DashboardIcon = wrapMuiIcon(SpaceDashboardRoundedIcon);
export const HubIcon = wrapMuiIcon(HubRoundedIcon);
export const ModelsIcon = wrapMuiIcon(MemoryRoundedIcon);
export const RouterIcon = wrapMuiIcon(AltRouteRoundedIcon);
export const VisionIcon = wrapMuiIcon(CenterFocusStrongRoundedIcon);
export const BenchmarksIcon = wrapMuiIcon(QueryStatsRoundedIcon);
export const BenchmarkLabIcon = wrapMuiIcon(LeaderboardRoundedIcon);
export const ActivityIcon = wrapMuiIcon(MonitorHeartRoundedIcon);
export const PlayIcon = wrapMuiIcon(PlayArrowRoundedIcon);
export const BoltIcon = wrapMuiIcon(BoltRoundedIcon);
export const VerifyIcon = wrapMuiIcon(VerifiedRoundedIcon);
export const CheckCircleIcon = wrapMuiIcon(CheckCircleRoundedIcon);
export const CancelCircleIcon = wrapMuiIcon(CancelRoundedIcon);
export const CloseIcon = wrapMuiIcon(CloseRoundedIcon);
export const DownloadIcon = wrapMuiIcon(DownloadRoundedIcon);
export const KeyIcon = wrapMuiIcon(KeyRoundedIcon);
export const CopyIcon = wrapMuiIcon(ContentCopyRoundedIcon);
export const DeleteIcon = wrapMuiIcon(DeleteOutlineRoundedIcon);
export const RefreshIcon = wrapMuiIcon(RefreshRoundedIcon);
export const MenuIcon = wrapMuiIcon(MenuRoundedIcon);
export const SendIcon = wrapMuiIcon(SendRoundedIcon);
export const LayersIcon = wrapMuiIcon(LayersRoundedIcon);
export const LightModeIcon = wrapMuiIcon(LightModeRoundedIcon);
export const DarkModeIcon = wrapMuiIcon(DarkModeRoundedIcon);
export const SearchIcon = wrapMuiIcon(SearchRoundedIcon);
export const ArrowForwardIcon = wrapMuiIcon(ArrowForwardRoundedIcon);
export const ArrowOutwardIcon = wrapMuiIcon(NorthEastRoundedIcon);
export const ImageUploadIcon = wrapMuiIcon(ImageSearchRoundedIcon);
export const TerminalIcon = wrapMuiIcon(TerminalRoundedIcon);
export const CheckIcon = wrapMuiIcon(CheckRoundedIcon);
export const TuneIcon = wrapMuiIcon(TuneRoundedIcon);
export const ClusterIcon = wrapMuiIcon(DnsRoundedIcon);
export const ShieldIcon = wrapMuiIcon(VerifiedUserRoundedIcon);

export function PanelLeftIcon({
  className,
  style,
}: {
  readonly className?: string;
  readonly style?: CSSProperties;
}) {
  return (
    <span
      aria-hidden="true"
      style={style}
      className={cn('inline-flex shrink-0 items-center justify-center leading-none', className)}
    >
      <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth={1.85}
        strokeLinecap="round"
        strokeLinejoin="round"
        className="h-full w-full"
      >
        <rect width="18" height="18" x="3" y="3" rx="3" />
        <path d="M9 3v18" />
      </svg>
    </span>
  );
}
