import type { Options } from '@/shared/lib/options';

// The noise of mock data in a few words, from its options: the type, the level and the correlation,
// e.g. 'Gaussian 0.01 · as the PSF'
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
