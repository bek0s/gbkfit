// The position of values between their limits, for the rows of a fit.

// The position of a value on a line between its limits (%). A value at a limit is at the end of the
// line, and any other value keeps a distance from the end.
export function limitPlace([min, max]: [number, number], value: number): number {
  const share = (value - min) / (max - min);
  return share < 1e-6 ? 0 : share > 1 - 1e-6 ? 100 : 6 + 88 * share;
}

// Advice for a value that did not move
export const UNMOVED_NOTE =
  'It stayed at its start. If it is an edge (e.g. an inner or outer radius, the width of a bar), the model changes with it in jumps: give it a larger step of the differences (in its row of a new run, e.g. 0.05), or use a sampler';
