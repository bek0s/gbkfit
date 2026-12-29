import { expect, test } from 'vitest';
import type { LensParameter } from '@/shared/api/contract';
import {
  withPiece,
  withPieceAdded,
  withPieceCopied,
  withPieceRenamed,
  withoutPiece,
} from './edits';
import { paramsByPiece } from './params';

const param = (name: string, key: string, owner: number) =>
  ({ name, key, owner: ['pieces', owner], default: null }) as unknown as LensParameter;

const lens = {
  options: { redshift: 0.5, pieces: [{ type: 'sie' }, { type: 'shear', name: 'outer' }] },
  properties: { sie_q: 0.8, outer_gamma: 0.05 },
};
const ofSie = [param('sie_q', 'q', 0), param('sie_posa', 'posa', 0)];

test('a piece added has the name of its type, or another if that is taken', () => {
  const { options, name } = withPieceAdded(lens.options, 'sis');
  expect(name).toBe('sis');
  expect(options.pieces).toContainEqual({ type: 'sis' });
  expect(withPieceAdded(lens.options, 'sie').options.pieces).toContainEqual({
    type: 'sie',
    name: 'sie2',
  });
});

test('the values of a piece move, are copied and go with it', () => {
  expect(withPieceRenamed(lens, 'sie', 'main', ofSie)).toEqual({
    options: {
      redshift: 0.5,
      pieces: [
        { type: 'sie', name: 'main' },
        { type: 'shear', name: 'outer' },
      ],
    },
    properties: { main_q: 0.8, outer_gamma: 0.05 },
  });
  expect(withPieceCopied(lens, 'sie', 'sie_copy', ofSie)).toEqual({
    options: {
      redshift: 0.5,
      pieces: [
        { type: 'sie' },
        { type: 'sie', name: 'sie_copy' },
        { type: 'shear', name: 'outer' },
      ],
    },
    properties: { sie_q: 0.8, outer_gamma: 0.05, sie_copy_q: 0.8 },
  });
  expect(withoutPiece(lens, 'sie', ofSie)).toEqual({
    options: { redshift: 0.5, pieces: [{ type: 'shear', name: 'outer' }] },
    properties: { outer_gamma: 0.05 },
  });
});

test('a piece renamed is renamed in the expressions of the others', () => {
  const tied = { ...lens, properties: { 'sie_q[0]': 0.8, outer_gamma: '0.1 * sie_q + sie_other' } };
  expect(withPieceRenamed(tied, 'sie', 'main', ofSie).properties).toEqual({
    'main_q[0]': 0.8,
    outer_gamma: '0.1 * main_q + sie_other',
  });
});

test('a piece is replaced by its name', () => {
  const next = { type: 'shear', name: 'outer', source_redshift: 2 };
  expect(withPiece(lens.options, 'outer', next).pieces).toEqual([{ type: 'sie' }, next]);
});

test('a piece renamed since the lens was described keeps its parameters', () => {
  const described = { of: lens.options, parameters: [...ofSie, param('outer_gamma', 'gamma', 1)] };
  const now = [{ type: 'sie', name: 'main' }, { type: 'shear', name: 'outer' }, { type: 'sis' }];
  const byPiece = paramsByPiece(now, described);
  expect(byPiece.get('main')?.map(({ name }) => name)).toEqual(['main_q', 'main_posa']);
  expect(byPiece.get('outer')?.map(({ name }) => name)).toEqual(['outer_gamma']);
  expect(byPiece.get('sis')).toEqual([]);
});
