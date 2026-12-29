import { expect, test } from 'vitest';
import type { Piece, UnreadablePiece } from '@/shared/api/contract';
import { listedPieces } from './listed';

const problem = { severity: 'error', path: [], message: 'not valid YAML' } as const;
const disk = { name: 'disk', content: { type: 'moments' } } as unknown as Piece;
const broken = { name: 'broken', problems: [problem] } as unknown as UnreadablePiece;

test('a piece that is read has its options, and one that cannot be says why', () => {
  const pieceOf = listedPieces([disk, broken], null);
  expect(pieceOf('disk')).toEqual({ content: { type: 'moments' }, problems: [] });
  expect(pieceOf('broken')).toEqual({ content: undefined, problems: [problem] });
});

test('nothing is said of a piece that is not read yet', () => {
  expect(listedPieces(undefined, null)('disk')).toEqual({ content: undefined, problems: [] });
  expect(listedPieces([disk], null)('new')).toEqual({ content: undefined, problems: [] });
});

test('each piece says why none could be read', () => {
  const { content, problems } = listedPieces(undefined, new Error('the disk is gone'))('disk');
  expect(content).toBeUndefined();
  expect(problems.map(({ message }) => message)).toEqual(['the disk is gone']);
});
