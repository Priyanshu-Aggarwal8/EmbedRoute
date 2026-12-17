import '@material/web/chips/filter-chip.js';
import '@material/web/divider/divider.js';
import '@material/web/elevation/elevation.js';
import '@material/web/progress/circular-progress.js';
import '@material/web/progress/linear-progress.js';
import '@material/web/ripple/ripple.js';
import '@material/web/switch/switch.js';

import type { MdFilterChip } from '@material/web/chips/filter-chip.js';
import type { MdCircularProgress } from '@material/web/progress/circular-progress.js';
import type { MdLinearProgress } from '@material/web/progress/linear-progress.js';
import type { MdSwitch } from '@material/web/switch/switch.js';
import type { DetailedHTMLProps, HTMLAttributes } from 'react';

type CustomElementProps<T extends HTMLElement, Extra = Record<string, never>> = DetailedHTMLProps<
  HTMLAttributes<T>,
  T
> &
  Extra;

declare module 'react' {
  namespace JSX {
    interface IntrinsicElements {
      'md-ripple': CustomElementProps<HTMLElement, { disabled?: boolean }>;
      'md-elevation': CustomElementProps<HTMLElement>;
      'md-divider': CustomElementProps<HTMLElement, { inset?: boolean }>;
      'md-linear-progress': CustomElementProps<
        MdLinearProgress,
        {
          value?: number;
          max?: number;
          indeterminate?: boolean;
          buffer?: number;
        }
      >;
      'md-circular-progress': CustomElementProps<
        MdCircularProgress,
        {
          value?: number;
          max?: number;
          indeterminate?: boolean;
        }
      >;
      'md-switch': CustomElementProps<
        MdSwitch,
        {
          selected?: boolean;
          disabled?: boolean;
          icons?: boolean;
        }
      >;
      'md-filter-chip': CustomElementProps<
        MdFilterChip,
        {
          label?: string;
          selected?: boolean;
          elevated?: boolean;
          disabled?: boolean;
        }
      >;
    }
  }
}
