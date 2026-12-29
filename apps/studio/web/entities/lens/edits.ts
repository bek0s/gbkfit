// The edits of the pieces of a lens, with the properties of their parameters, which are
// named after them. The library gives the parameters of a piece.
import type { Options } from '@/entities/library/schema';
import { keyName } from '@/entities/parameter/param';
import { withTiesRenamed } from '@/entities/parameter/ties';
import type { LensParameter } from '@/shared/api/contract';
import { freeName } from '@/shared/lib/freeName';
import { paramName } from './params';
import { pieceName, piecesOf } from './pieces';

interface ValuedLens {
  options: Options;
  properties: Options;
}

const withPieces = (options: Options, pieces: Options[]): Options => ({ ...options, pieces });

// A lens with a piece of a type more, under a name that no other has
export function withPieceAdded(options: Options, type: string): { options: Options; name: string } {
  const pieces = piecesOf(options);
  const name = freeName(type, pieces.map(pieceName));
  // A piece has the name of its type by default
  const piece = name === type ? { type } : { type, name };
  return { options: withPieces(options, [...pieces, piece]), name };
}

export const withPiece = (options: Options, name: string, piece: Options): Options =>
  withPieces(
    options,
    piecesOf(options).map((each) => (pieceName(each) === name ? piece : each)),
  );

// A lens with a piece renamed, and its parameters with it, also in the expressions that
// name them
export function withPieceRenamed(
  { options, properties }: ValuedLens,
  from: string,
  to: string,
  params: LensParameter[],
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

// A lens with a copy of a piece after it
export function withPieceCopied(
  { options, properties }: ValuedLens,
  name: string,
  copy: string,
  params: LensParameter[],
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

export function withoutPiece(
  { options, properties }: ValuedLens,
  name: string,
  params: LensParameter[],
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
