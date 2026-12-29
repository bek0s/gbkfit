import { describe, expect, it } from 'vitest';
import type { Defs, Schema } from '@/entities/library/schema';
import { readingOf } from './reading';

const member = (type: string) => ({ type: 'object', properties: { type: { const: type } } });
const defs: Defs = {
  psf: { oneOf: [member('gauss'), member('moffat')] },
  Table: { oneOf: [{ type: 'object', properties: { values: { type: 'array' } } }] },
  Depth: { type: 'object', properties: { step: { type: 'number' }, slab: { type: 'integer' } } },
};
const NONE = { type: 'null' };
const NUMBER = { type: 'number' };
const listOf = (items: Schema, count?: number) => ({
  type: 'array',
  items,
  ...(count === undefined ? {} : { minItems: count, maxItems: count }),
});
const kindOf = (node: Schema, value?: unknown) => readingOf(node, value, defs).kind;

describe('an option is read', () => {
  it('as numbers: one, one for each axis, or a list', () => {
    expect(kindOf({ anyOf: [NUMBER, NONE] })).toBe('number');
    expect(kindOf({ anyOf: [NUMBER, listOf(NUMBER, 1)] }, [3])).toBe('number');
    expect(readingOf({ anyOf: [NUMBER, listOf(NUMBER, 2)] }, 1, defs)).toMatchObject({
      kind: 'axes',
      count: 2,
      hasOneForAll: true,
    });
    expect(readingOf(listOf(NUMBER, 3), [1, 1, 2], defs)).toMatchObject({
      kind: 'axes',
      count: 3,
      hasOneForAll: false,
    });
    expect(kindOf(listOf(NUMBER))).toBe('numbers');
    expect(kindOf(listOf(NUMBER, 12))).toBe('numbers');
  });

  it('as a choice, or a choice or numbers', () => {
    const choice = { enum: ['fast', 'exact'] };
    expect(kindOf(choice)).toBe('choice');
    // One that is not among them is said in its menu
    expect(kindOf(choice, 'slow')).toBe('choice');
    expect(kindOf({ anyOf: [choice, NUMBER] }, 3)).toBe('choiceOrNumbers');
  });

  it('as a member of a family, a list of them, or a block by its name', () => {
    const psf = { $ref: '#/$defs/psf' };
    expect(readingOf({ anyOf: [psf, NONE] }, undefined, defs)).toEqual({
      kind: 'member',
      family: 'psf',
      choices: [],
    });
    expect(kindOf({ anyOf: [psf, NONE] }, 'beam')).toBe('block');
    expect(kindOf({ anyOf: [psf, listOf(psf)] }, { type: 'gauss' })).toBe('members');
    const named = { anyOf: [{ enum: ['instrument'] }, psf] };
    expect(kindOf(named, 'instrument')).toBe('member');
    expect(kindOf(named, 'beam')).toBe('block');
  });

  it('as options of its own, or a list of such', () => {
    const depth = { $ref: '#/$defs/Depth' };
    expect(kindOf({ anyOf: [depth, NONE] })).toBe('group');
    expect(kindOf({ anyOf: [depth, listOf(depth), NONE] })).toBe('groups');
    expect(kindOf({ type: 'object', properties: { value: {}, unit: {} } })).toBe('measure');
  });

  it('as a text, a quantity, a file, names', () => {
    expect(kindOf({ anyOf: [{ type: 'string' }, { type: 'string', format: 'unit' }] })).toBe(
      'text',
    );
    expect(kindOf({ type: 'string', format: 'quantity' })).toBe('quantity');
    const file = { type: 'object', properties: { file: { type: 'string', format: 'path' } } };
    const path = { anyOf: [{ type: 'string', format: 'path' }, file] };
    expect(kindOf(path, { file: 'a.fits', hdu: 1 })).toBe('file');
    expect(kindOf(listOf({ type: 'string' }))).toBe('names');
    expect(kindOf({ type: 'string', references: 'components' })).toBe('references');
  });

  it('as the form that its value has, of several', () => {
    const node = { anyOf: [{ $ref: '#/$defs/Table' }, NUMBER] };
    expect(kindOf(node)).toBe('number');
    expect(kindOf(node, 2)).toBe('number');
    expect(kindOf(node, { values: [] })).toBe('kept');
  });

  it('as a value kept, if none of its forms has it', () => {
    expect(kindOf(NUMBER, 'many')).toBe('kept');
    expect(kindOf({ type: 'string' }, 3)).toBe('kept');
    expect(kindOf({ type: 'object' })).toBe('kept');
  });
});
