// Where values are between their limits, as the rows of a fit draw them.

// The place of a value on a line between its limits (%): one on a limit at
// the end of the line, any other clear of it
export function limitPlace([min, max]: [number, number], value: number): number {
  const share = (value - min) / (max - min);
  return share < 1e-6 ? 0 : share > 1 - 1e-6 ? 100 : 6 + 88 * share;
}

// What to do of a value that did not move
export const UNMOVED_NOTE =
  'It stayed at its start. If it is an edge (e.g. an inner or outer radius, the width of a bar), the model changes with it in jumps: give it a larger step of the differences (in its row of a new run, e.g. 0.05), or use a sampler';
