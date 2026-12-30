// The light of a model has no edge: that of an exponential disk, e.g., reaches
// beyond its last ring. Where it is below these fractions, no velocity nor
// dispersion is shown. They differ as a model alone has no noise, so that more of
// it can be shown than of one as observed.
export const LEAST_LIGHT = {
  // Of the brightest pixel of a galaxy alone, and of one as observed
  alone: 0.005,
  observed: 0.01,
  // Of the light of a whole model in a pixel, of a part of it
  ofWhole: 0.01,
};

// The values of a map where its light is above a fraction of its brightest pixel, or
// of another light in each pixel, NaN elsewhere; all of them while the light is not
// known
export function whereBright(
  values: Float32Array,
  light: Float32Array | undefined,
  fraction: number,
  whole?: Float32Array,
): Float32Array {
  if (!light) return values;
  let peak = 0;
  for (const v of light) if (Number.isFinite(v) && v > peak) peak = v;
  return values.map((v, i) => (light[i] > fraction * (whole ? whole[i] : peak) ? v : NaN));
}
