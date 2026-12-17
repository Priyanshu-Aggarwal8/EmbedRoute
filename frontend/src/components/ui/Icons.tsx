import type { CSSProperties } from 'react';
import AltRouteRoundedIcon from '@mui/icons-material/AltRouteRounded';
import ArrowForwardRoundedIcon from '@mui/icons-material/ArrowForwardRounded';
import AutoAwesomeRoundedIcon from '@mui/icons-material/AutoAwesomeRounded';
import BarChartRoundedIcon from '@mui/icons-material/BarChartRounded';
import BoltRoundedIcon from '@mui/icons-material/BoltRounded';
import CancelRoundedIcon from '@mui/icons-material/CancelRounded';
import CheckCircleRoundedIcon from '@mui/icons-material/CheckCircleRounded';
import CheckRoundedIcon from '@mui/icons-material/CheckRounded';
import CloseRoundedIcon from '@mui/icons-material/CloseRounded';
import ContentCopyRoundedIcon from '@mui/icons-material/ContentCopyRounded';
import DarkModeRoundedIcon from '@mui/icons-material/DarkModeRounded';
import DashboardRoundedIcon from '@mui/icons-material/DashboardRounded';
import DeleteOutlineRoundedIcon from '@mui/icons-material/DeleteOutlineRounded';
import DownloadRoundedIcon from '@mui/icons-material/DownloadRounded';
import EmojiEventsRoundedIcon from '@mui/icons-material/EmojiEventsRounded';
import ForumRoundedIcon from '@mui/icons-material/ForumRounded';
import ImageSearchRoundedIcon from '@mui/icons-material/ImageSearchRounded';
import Inventory2RoundedIcon from '@mui/icons-material/Inventory2Rounded';
import KeyRoundedIcon from '@mui/icons-material/KeyRounded';
import LayersRoundedIcon from '@mui/icons-material/LayersRounded';
import LightModeRoundedIcon from '@mui/icons-material/LightModeRounded';
import MemoryRoundedIcon from '@mui/icons-material/MemoryRounded';
import MenuRoundedIcon from '@mui/icons-material/MenuRounded';
import MonitorHeartRoundedIcon from '@mui/icons-material/MonitorHeartRounded';
import MoreVertRoundedIcon from '@mui/icons-material/MoreVertRounded';
import NorthEastRoundedIcon from '@mui/icons-material/NorthEastRounded';
import PlayArrowRoundedIcon from '@mui/icons-material/PlayArrowRounded';
import RefreshRoundedIcon from '@mui/icons-material/RefreshRounded';
import SearchRoundedIcon from '@mui/icons-material/SearchRounded';
import SendRoundedIcon from '@mui/icons-material/SendRounded';
import SpeedRoundedIcon from '@mui/icons-material/SpeedRounded';
import TerminalRoundedIcon from '@mui/icons-material/TerminalRounded';
import TrendingUpRoundedIcon from '@mui/icons-material/TrendingUpRounded';
import TuneRoundedIcon from '@mui/icons-material/TuneRounded';
import VerifiedUserRoundedIcon from '@mui/icons-material/VerifiedUserRounded';
import VisibilityRoundedIcon from '@mui/icons-material/VisibilityRounded';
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
        <MuiIcon fontSize="inherit" sx={{ fontSize: '100%' }} />
      </span>
    );
  };
}

export const DashboardIcon = wrapMuiIcon(DashboardRoundedIcon);
export const HubIcon = wrapMuiIcon(Inventory2RoundedIcon);
export const ModelsIcon = wrapMuiIcon(MemoryRoundedIcon);
export const PlaygroundIcon = wrapMuiIcon(AutoAwesomeRoundedIcon);
export const RouterIcon = wrapMuiIcon(AltRouteRoundedIcon);
export const VisionIcon = wrapMuiIcon(VisibilityRoundedIcon);
export const BenchmarksIcon = wrapMuiIcon(BarChartRoundedIcon);
export const ActivityIcon = wrapMuiIcon(MonitorHeartRoundedIcon);
export const PlayIcon = wrapMuiIcon(PlayArrowRoundedIcon);
export const BoltIcon = wrapMuiIcon(BoltRoundedIcon);
export const VerifyIcon = wrapMuiIcon(VerifiedUserRoundedIcon);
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
export const TrophyIcon = wrapMuiIcon(EmojiEventsRoundedIcon);
export const LayersIcon = wrapMuiIcon(LayersRoundedIcon);
export const LightModeIcon = wrapMuiIcon(LightModeRoundedIcon);
export const DarkModeIcon = wrapMuiIcon(DarkModeRoundedIcon);
export const SearchIcon = wrapMuiIcon(SearchRoundedIcon);
export const ArrowForwardIcon = wrapMuiIcon(ArrowForwardRoundedIcon);
export const ArrowOutwardIcon = wrapMuiIcon(NorthEastRoundedIcon);
export const ImageUploadIcon = wrapMuiIcon(ImageSearchRoundedIcon);
export const TerminalIcon = wrapMuiIcon(TerminalRoundedIcon);
export const ChatIcon = wrapMuiIcon(ForumRoundedIcon);
export const CheckIcon = wrapMuiIcon(CheckRoundedIcon);
export const MoreVertIcon = wrapMuiIcon(MoreVertRoundedIcon);
export const SpeedIcon = wrapMuiIcon(SpeedRoundedIcon);
export const TrendingUpIcon = wrapMuiIcon(TrendingUpRoundedIcon);
export const TuneIcon = wrapMuiIcon(TuneRoundedIcon);
