import type { Param } from '@/entities/parameter/param';

const KEYS = ['xpos', 'ypos', 'posa', 'q', 'theta_e', 'gamma'] as const;
export type HandleKey = (typeof KEYS)[number];

// The handles of a piece in the picture: of a shape, its centre and, of an Einstein
// radius, its ellipse with its position angle and axis ratio; or of a shear, its strength
// and angle. Of a shape whose values are not all known, the centre alone
export interface Handles {
  kind: 'shape' | 'shear';
  // The name of each parameter it has of these, and its value
  names: Partial<Record<HandleKey, string>>;
  values: Partial<Record<HandleKey, number>>;
}

interface Valued {
  param: Param;
  // undefined: not known
  value: number | undefined;
}

// Those of a piece, by its parameters; null: it has none
export function handlesOf(params: Valued[]): Handles | null {
  const own = params.filter(({ param }) => (KEYS as readonly string[]).includes(param.key));
  const names = Object.fromEntries(own.map(({ param }) => [param.key, param.name]));
  const values = Object.fromEntries(own.map(({ param, value }) => [param.key, value]));
  const areKnown = own.every(({ value }) => value !== undefined);
  if (names.gamma && names.posa) return areKnown ? { kind: 'shear', names, values } : null;
  const { xpos, ypos } = values;
  if (xpos === undefined || ypos === undefined) return null;
  return areKnown
    ? { kind: 'shape', names, values }
    : { kind: 'shape', names: { xpos: names.xpos, ypos: names.ypos }, values: { xpos, ypos } };
}

// The centre of a piece that has one, which a dot marks while it is not selected
export interface CentreDot {
  piece: string;
  x: number;
  y: number;
  // A token
  colour: string;
}

export function dotOf(piece: string, params: Valued[], colour: string): CentreDot | null {
  const { xpos: x, ypos: y } = handlesOf(params)?.values ?? {};
  return x === undefined || y === undefined ? null : { piece, x, y, colour };
}
