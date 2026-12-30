// How the colours follow the values of a map. A square root or a logarithm brings out the faint
// parts of a light. 'signedLog' is for values of both signs: it takes the logarithm of the size of
// the value and keeps the sign.
export type Scale = 'linear' | 'sqrt' | 'log' | 'signedLog';

// The place of a value on each scale. On signedLog, all values between -1 and 1 are at 0.
export const onScale: Record<Scale, (value: number) => number> = {
  linear: (value) => value,
  sqrt: (value) => Math.sqrt(Math.max(0, value)),
  log: Math.log10,
  signedLog: (value) => Math.sign(value) * Math.max(0, Math.log10(Math.abs(value))),
};
