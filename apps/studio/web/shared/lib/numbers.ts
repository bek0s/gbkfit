// Numbers kept within limits, and round numbers.

export const within = (value: number, low: number, high: number): number =>
  Math.min(high, Math.max(low, value));

// Split a positive number into a lead, from 1 to 10, and a power of 10
function parts(value: number): [lead: number, power: number] {
  const power = 10 ** Math.floor(Math.log10(value));
  return [value / power, power];
}

// The largest round number at or below a positive number. The round numbers are 1, 2 and 5 times a
// power of 10.
export function roundBelow(value: number): number {
  const [lead, power] = parts(value);
  return ([5, 2, 1].find((each) => each <= lead * (1 + 1e-9)) ?? 1) * power;
}

// The round number nearest to a positive number
export function roundNear(value: number): number {
  const [lead, power] = parts(value);
  return (lead < 1.5 ? 1 : lead < 3.5 ? 2 : lead < 7.5 ? 5 : 10) * power;
}

// The step between the ticks of an axis: the smallest round number at or above a positive number,
// where 2.5 times a power of 10 is round too
export function stepAbove(value: number): number {
  const [lead, power] = parts(value);
  return ([1, 2, 2.5, 5].find((each) => each >= lead * (1 - 1e-9)) ?? 10) * power;
}
