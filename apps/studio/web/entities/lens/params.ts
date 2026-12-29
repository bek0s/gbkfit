// The parameters of the pieces of a lens, as the library describes them.
import type { Options } from '@/entities/library/schema';
import { settingOf } from '@/entities/parameter/setting';
import { tiedValues } from '@/entities/parameter/ties';
import type { LensParameter } from '@/shared/api/contract';
import { pieceName, piecesOf } from './pieces';

// The parameters of a lens, and the options that they are of
export interface DescribedLens {
  of: Options;
  parameters: LensParameter[];
}

// The name of a parameter of a piece in its lens, as the library names it, e.g.
// main_theta_e
export const paramName = (piece: string, key: string): string => `${piece}_${key}`;

// The parameters of each piece, by its name, of a description of the lens, which can be of
// its options before an edit, while that of the next comes: they are matched to the pieces
// by name, or by place for a piece renamed since, and named for the piece as it is
export function paramsByPiece(
  pieces: Options[],
  described: DescribedLens | undefined,
): Map<string, LensParameter[]> {
  const before = piecesOf(described?.of ?? {}).map(pieceName);
  const now = pieces.map(pieceName);
  const placeBefore = (name: string, i: number) => {
    if (before.includes(name)) return before.indexOf(name);
    return i < before.length && !now.includes(before[i]) ? i : -1;
  };
  return new Map(
    now.map((name, i) => {
      const place = placeBefore(name, i);
      const own = (described?.parameters ?? []).filter(({ owner }) => owner[1] === place);
      return [name, own.map((param) => ({ ...param, name: paramName(name, param.key) }))];
    }),
  );
}

// The value of a parameter among those of its lens, that of the other if it is tied to
// one; undefined: not known here, e.g. that of an expression
export function valueOf(
  param: LensParameter,
  params: LensParameter[],
  properties: Options,
): number | undefined {
  const setting = settingOf(properties, param);
  if ('values' in setting) return setting.values[0] ?? param.default ?? undefined;
  return setting.kind === 'tied'
    ? tiedValues(setting.expression, properties, params)[0]
    : undefined;
}
