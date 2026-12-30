import { describe, expect, it } from 'vitest';
import { formLabel, formsOf, type Defs, type Schema } from '@/entities/library/schema';
import type { Options } from '@/shared/lib/options';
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
    // The menu shows a value that is not one of the choices.
    expect(kindOf(choice, 'slow')).toBe('choice');
    expect(kindOf({ anyOf: [choice, NUMBER] }, 3)).toBe('choiceOrNumbers');
  });

  it('as a member of a family, a list of them, or a piece by its name', () => {
    const psf = { $ref: '#/$defs/psf' };
    expect(readingOf({ anyOf: [psf, NONE] }, undefined, defs)).toEqual({
      kind: 'member',
      family: 'psf',
      choices: [],
    });
    expect(kindOf({ anyOf: [psf, NONE] }, 'beam')).toBe('piece');
    expect(kindOf({ anyOf: [psf, listOf(psf)] }, { type: 'gauss' })).toBe('members');
    const named = { anyOf: [{ enum: ['instrument'] }, psf] };
    expect(kindOf(named, 'instrument')).toBe('member');
    expect(kindOf(named, 'beam')).toBe('piece');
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

  it('as a number, if a text is in the place of one', () => {
    expect(kindOf(NUMBER, 'many')).toBe('number');
  });

  it('as a value kept, if none of its forms has it', () => {
    expect(kindOf(NUMBER, { a: 1 })).toBe('kept');
    expect(kindOf({ type: 'string' }, 3)).toBe('kept');
    expect(kindOf({ type: 'object' })).toBe('kept');
  });
});

describe('a member of a type of several forms', () => {
  const form = (type: string, required: string[], optional: string[] = []) => ({
    type: 'object',
    properties: {
      type: { const: type },
      ...Object.fromEntries([...required, ...optional].map((key) => [key, { title: key }])),
    },
    required: ['type', ...required],
  });
  const defs: Defs = {
    psf: {
      oneOf: [
        form('gauss', ['sigma'], ['ratio']),
        form('gauss', ['fwhm'], ['ratio']),
        form('gauss', ['bmaj', 'bmin'], ['bpa']),
        form('moffat', ['alpha', 'beta']),
      ],
    },
    mass_component: {
      oneOf: [
        form('table', ['name', 'radii', 'velocities'], ['assumed_distance']),
        form('table', ['name', 'file', 'radius', 'velocity'], ['assumed_distance']),
      ],
    },
  };
  const readAs = (family: string, options: Options) => {
    const { form, forms } = formsOf(defs, family, options);
    return form && formLabel(form, forms);
  };

  it('is of the form whose options it has', () => {
    expect(readAs('psf', { type: 'gauss', sigma: 1 })).toBe('sigma');
    expect(readAs('psf', { type: 'gauss', fwhm: 2, ratio: 0.9 })).toBe('fwhm');
    expect(readAs('psf', { type: 'gauss', bmaj: 3, bmin: 2 })).toBe('bmaj, bmin');
    const table = { type: 'table', name: 'gas' };
    expect(readAs('mass_component', { ...table, radii: [1, 2], velocities: [50, 60] })).toBe(
      'radii, velocities',
    );
    expect(
      readAs('mass_component', { ...table, file: 'rot.txt', radius: 'r', velocity: 'v' }),
    ).toBe('file, radius, velocity');
  });

  it('is of the one that takes the most of its options, while it is not whole', () => {
    expect(readAs('psf', { type: 'gauss', bmin: 2 })).toBe('bmaj, bmin');
    expect(readAs('mass_component', { type: 'table', name: 'gas', file: 'rot.txt' })).toBe(
      'file, radius, velocity',
    );
    expect(readAs('mass_component', { type: 'table' })).toBe('radii, velocities');
  });

  it('is of none if no form is of its type', () => {
    expect(formsOf(defs, 'psf', { type: 'airy' })).toEqual({ form: undefined, forms: [] });
  });
});
