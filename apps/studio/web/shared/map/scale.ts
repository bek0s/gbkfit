// How the colours run over the range of a map: evenly with its values, or
// with their square root or logarithm, for a light whose faint parts matter;
// or, of values of both signs, with the logarithm of their size.
export type Scale = 'linear' | 'sqrt' | 'log' | 'signedLog';

// Where a value is on each scale. On signedLog all values smaller than 1
// are in the middle.
export const onScale: Record<Scale, (value: number) => number> = {
  linear: (value) => value,
  sqrt: (value) => Math.sqrt(Math.max(0, value)),
  log: Math.log10,
  signedLog: (value) => Math.sign(value) * Math.max(0, Math.log10(Math.abs(value))),
};
