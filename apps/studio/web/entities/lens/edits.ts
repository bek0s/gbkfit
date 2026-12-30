// Edits of the pieces of a lens. The names of the parameters start with the name of their piece, so
// the properties of the parameters are edited along with the pieces.
import { keyName, type Param } from '@/entities/parameter/param';
import { withTiesRenamed } from '@/entities/parameter/ties';
import { freeName } from '@/shared/lib/freeName';
import type { Options } from '@/shared/lib/options';
import { paramName } from './params';
import { pieceName, piecesOf } from './pieces';

interface ValuedLens {
  options: Options;
  properties: Options;
}

const withPieces = (options: Options, pieces: Options[]): Options => ({ ...options, pieces });

// Add a piece of a type to a lens, under a name that is still free
export function withPieceAdded(options: Options, type: string): { options: Options; name: string } {
  const pieces = piecesOf(options);
  const name = freeName(type, pieces.map(pieceName));
  // The library names a piece after its type if it has no name
  const piece = name === type ? { type } : { type, name };
  return { options: withPieces(options, [...pieces, piece]), name };
}

export const withPiece = (options: Options, name: string, piece: Options): Options =>
  withPieces(
    options,
    piecesOf(options).map((each) => (pieceName(each) === name ? piece : each)),
  );

// Rename a piece of a lens. Its parameters are renamed too, also in expressions.
export function withPieceRenamed(
  { options, properties }: ValuedLens,
  from: string,
  to: string,
  params: Param[],
): ValuedLens {
  const names = new Map(params.map(({ name, key }) => [name, paramName(to, key)]));
  const renamed = (name: string) => names.get(name) ?? name;
  return {
    options: withPieces(
      options,
      piecesOf(options).map((each) => (pieceName(each) === from ? { ...each, name: to } : each)),
    ),
    properties: Object.fromEntries(
      Object.entries(properties).map(([key, property]) => {
        const name = keyName(key);
        return [renamed(name) + key.slice(name.length), withTiesRenamed(property, renamed)];
      }),
    ),
  };
}

// Copy a piece of a lens. The copy comes right after the original.
export function withPieceCopied(
  { options, properties }: ValuedLens,
  name: string,
  copy: string,
  params: Param[],
): ValuedLens {
  const given = params.filter((param) => properties[param.name] !== undefined);
  return {
    options: withPieces(
      options,
      piecesOf(options).flatMap((each) =>
        pieceName(each) === name ? [each, { ...each, name: copy }] : [each],
      ),
    ),
    properties: {
      ...properties,
      ...Object.fromEntries(
        given.map((param) => [paramName(copy, param.key), properties[param.name]]),
      ),
    },
  };
}

export function withoutLensPiece(
  { options, properties }: ValuedLens,
  name: string,
  params: Param[],
): ValuedLens {
  const gone = new Set(params.map((param) => param.name));
  return {
    options: withPieces(
      options,
      piecesOf(options).filter((each) => pieceName(each) !== name),
    ),
    properties: Object.fromEntries(Object.entries(properties).filter(([key]) => !gone.has(key))),
  };
}
