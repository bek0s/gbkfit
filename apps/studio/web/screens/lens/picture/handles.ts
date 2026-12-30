import type { Param } from '@/entities/parameter/param';

const KEYS = ['xpos', 'ypos', 'posa', 'q', 'theta_e', 'gamma'] as const;
export type HandleKey = (typeof KEYS)[number];

// The parameters of a piece that have handles in the picture. A shape has its centre, position
// angle, axis ratio and Einstein radius. A shear has its strength and its position angle. If some
// values of a shape are not known, only its centre is here.
export interface Handles {
  kind: 'shape' | 'shear';
  // The names and the values of the parameters that the piece has
  names: Partial<Record<HandleKey, string>>;
  values: Partial<Record<HandleKey, number>>;
}

interface Valued {
  param: Param;
  // undefined if the value is not known
  value: number | undefined;
}

// The handles of a piece with these parameters; null if there are none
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

// The centre of a piece that is not selected, which has a dot in the picture
export interface CentreDot {
  piece: string;
  x: number;
  y: number;
  // The colour of the piece, a token
  colour: string;
}

export function dotOf(piece: string, params: Valued[], colour: string): CentreDot | null {
  const { xpos: x, ypos: y } = handlesOf(params)?.values ?? {};
  return x === undefined || y === undefined ? null : { piece, x, y, colour };
}
