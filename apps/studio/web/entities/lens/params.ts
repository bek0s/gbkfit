// The parameters of the pieces of a lens, as the library describes them.
import type { Param } from '@/entities/parameter/param';
import { settingOf } from '@/entities/parameter/setting';
import { tiedValues } from '@/entities/parameter/ties';
import type { Options } from '@/shared/lib/options';
import { pieceName, piecesOf } from './pieces';

// The parameters of a lens, and the options that they were described for
export interface DescribedLens {
  of: Options;
  parameters: Param[];
}

// The name that the library gives to a parameter of a piece, e.g. main_theta_e
export const paramName = (piece: string, key: string): string => `${piece}_${key}`;

// The parameters of each piece, by the name of the piece. While the user edits, the description can
// still belong to the options before the edit. Its parameters are then matched to the pieces by
// name. A piece that was just renamed is matched by its place, and its parameters get the new name.
export function paramsByPiece(
  pieces: Options[],
  described: DescribedLens | undefined,
): Map<string, Param[]> {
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

// The value of a parameter. If the parameter is tied to another one, the value of the other is
// used. Returns undefined if the value is not known here, e.g. for an expression.
export function valueOf(param: Param, params: Param[], properties: Options): number | undefined {
  const setting = settingOf(properties, param);
  if ('values' in setting) return setting.values[0] ?? param.default ?? undefined;
  return setting.kind === 'tied'
    ? tiedValues(setting.expression, properties, params)[0]
    : undefined;
}
