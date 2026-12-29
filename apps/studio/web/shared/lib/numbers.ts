// Numbers kept between two, and round ones.

export const within = (value: number, low: number, high: number): number =>
  Math.min(high, Math.max(low, value));

// A positive number over a power of 10, from 1 to 10, and that power
function parts(value: number): [lead: number, power: number] {
  const power = 10 ** Math.floor(Math.log10(value));
  return [value / power, power];
}

// The round numbers, 1, 2 or 5 times a power of 10, at or below a positive number, and
// near it
export function roundBelow(value: number): number {
  const [lead, power] = parts(value);
  return ([5, 2, 1].find((each) => each <= lead * (1 + 1e-9)) ?? 1) * power;
}

export function roundNear(value: number): number {
  const [lead, power] = parts(value);
  return (lead < 1.5 ? 1 : lead < 3.5 ? 2 : lead < 7.5 ? 5 : 10) * power;
}

// The step of an axis at or above a positive number: 2.5 is round there too
export function stepAbove(value: number): number {
  const [lead, power] = parts(value);
  return ([1, 2, 2.5, 5].find((each) => each >= lead * (1 - 1e-9)) ?? 10) * power;
}
