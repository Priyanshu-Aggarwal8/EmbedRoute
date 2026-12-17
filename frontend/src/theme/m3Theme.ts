import {
  Blend,
  Hct,
  SchemeTonalSpot,
  TonalPalette,
  argbFromHex,
  hexFromArgb,
} from '@material/material-color-utilities';

export type ThemeMode = 'dark' | 'light';

export const THEME_SEEDS: Record<ThemeMode, { readonly hex: string; readonly label: string }> = {
  dark: { hex: '#4F74FF', label: 'Compute Cobalt' },
  light: { hex: '#00897B', label: 'Vulkan Teal' },
};

export function applyM3Theme(mode: ThemeMode): void {
  const isDark = mode === 'dark';
  const seedHex = THEME_SEEDS[mode].hex;
  const sourceArgb = argbFromHex(seedHex);
  const scheme = new SchemeTonalSpot(Hct.fromInt(sourceArgb), isDark, 0.0);

  const vars: Record<string, string> = {
    '--md-sys-color-primary': hexFromArgb(scheme.primary),
    '--md-sys-color-on-primary': hexFromArgb(scheme.onPrimary),
    '--md-sys-color-primary-container': hexFromArgb(scheme.primaryContainer),
    '--md-sys-color-on-primary-container': hexFromArgb(scheme.onPrimaryContainer),
    '--md-sys-color-inverse-primary': hexFromArgb(scheme.inversePrimary),
    '--md-sys-color-secondary': hexFromArgb(scheme.secondary),
    '--md-sys-color-on-secondary': hexFromArgb(scheme.onSecondary),
    '--md-sys-color-secondary-container': hexFromArgb(scheme.secondaryContainer),
    '--md-sys-color-on-secondary-container': hexFromArgb(scheme.onSecondaryContainer),
    '--md-sys-color-tertiary': hexFromArgb(scheme.tertiary),
    '--md-sys-color-on-tertiary': hexFromArgb(scheme.onTertiary),
    '--md-sys-color-tertiary-container': hexFromArgb(scheme.tertiaryContainer),
    '--md-sys-color-on-tertiary-container': hexFromArgb(scheme.onTertiaryContainer),
    '--md-sys-color-error': hexFromArgb(scheme.error),
    '--md-sys-color-on-error': hexFromArgb(scheme.onError),
    '--md-sys-color-error-container': hexFromArgb(scheme.errorContainer),
    '--md-sys-color-on-error-container': hexFromArgb(scheme.onErrorContainer),
    '--md-sys-color-background': hexFromArgb(scheme.background),
    '--md-sys-color-on-background': hexFromArgb(scheme.onBackground),
    '--md-sys-color-surface': hexFromArgb(scheme.surface),
    '--md-sys-color-surface-dim': hexFromArgb(scheme.surfaceDim),
    '--md-sys-color-surface-bright': hexFromArgb(scheme.surfaceBright),
    '--md-sys-color-surface-container-lowest': hexFromArgb(scheme.surfaceContainerLowest),
    '--md-sys-color-surface-container-low': hexFromArgb(scheme.surfaceContainerLow),
    '--md-sys-color-surface-container': hexFromArgb(scheme.surfaceContainer),
    '--md-sys-color-surface-container-high': hexFromArgb(scheme.surfaceContainerHigh),
    '--md-sys-color-surface-container-highest': hexFromArgb(scheme.surfaceContainerHighest),
    '--md-sys-color-on-surface': hexFromArgb(scheme.onSurface),
    '--md-sys-color-on-surface-variant': hexFromArgb(scheme.onSurfaceVariant),
    '--md-sys-color-outline': hexFromArgb(scheme.outline),
    '--md-sys-color-outline-variant': hexFromArgb(scheme.outlineVariant),
    '--md-sys-color-inverse-surface': hexFromArgb(scheme.inverseSurface),
    '--md-sys-color-inverse-on-surface': hexFromArgb(scheme.inverseOnSurface),
    '--md-sys-color-surface-tint': hexFromArgb(scheme.surfaceTint),
    '--md-sys-color-scrim': hexFromArgb(scheme.scrim),
    '--md-sys-color-shadow': hexFromArgb(scheme.shadow),
  };

  const successPal = TonalPalette.fromInt(Blend.harmonize(argbFromHex('#1B9E5A'), sourceArgb));
  const warnPal = TonalPalette.fromInt(Blend.harmonize(argbFromHex('#D98218'), sourceArgb));

  vars['--md-ext-success'] = hexFromArgb(successPal.tone(isDark ? 80 : 38));
  vars['--md-ext-on-success'] = hexFromArgb(successPal.tone(isDark ? 20 : 100));
  vars['--md-ext-success-container'] = hexFromArgb(successPal.tone(isDark ? 30 : 90));
  vars['--md-ext-on-success-container'] = hexFromArgb(successPal.tone(isDark ? 90 : 10));

  vars['--md-ext-warn'] = hexFromArgb(warnPal.tone(isDark ? 80 : 38));
  vars['--md-ext-warn-container'] = hexFromArgb(warnPal.tone(isDark ? 30 : 90));
  vars['--md-ext-on-warn-container'] = hexFromArgb(warnPal.tone(isDark ? 90 : 10));

  const root = document.documentElement;
  root.classList.toggle('dark', isDark);
  root.style.colorScheme = mode;
  for (const [k, v] of Object.entries(vars)) {
    root.style.setProperty(k, v);
  }
}
