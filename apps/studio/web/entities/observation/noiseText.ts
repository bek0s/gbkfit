import type { Options } from '@/shared/lib/options';

// The noise of mock data of its options in a few words: its kind, its
// level and how it is correlated (e.g. 'Gaussian 0.01 · as the PSF')
export function noiseOf(
  options: Options,
  titleOf: (family: string, type: unknown) => string,
): string {
  const kind = titleOf('noise', options.type);
  const level =
    typeof options.rms === 'number'
      ? ` ${options.rms}`
      : options.error != null
        ? ' of an error map'
        : '';
  const spatial = options.spatial_correlation;
  const correlated =
    spatial === 'instrument' ? ' · as the PSF' : spatial != null ? ' · correlated on the sky' : '';
  return `${kind}${level}${correlated}`;
}
