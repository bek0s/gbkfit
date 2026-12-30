// The least light that a pixel needs for its velocity and its dispersion to be shown, as a
// fraction. The light of a model has no edge. An exponential disk, for example, shines faintly
// beyond its last ring. A model alone has no noise, so more of it is shown than of a model as it is
// observed.
export const LEAST_LIGHT = {
  // Of the brightest pixel, for a galaxy alone and for a galaxy as it is observed
  alone: 0.005,
  observed: 0.01,
  // Of the light of the whole model in the same pixel, for a part of the model
  ofWhole: 0.01,
};

// The values of a map where there is enough light, and NaN elsewhere. The light in a pixel must be
// above a fraction of the brightest pixel, or, if `whole` is given, above a fraction of `whole` in
// the same pixel. If the light is not known, all values are kept.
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
