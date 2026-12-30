import { describe, expect, it } from 'vitest';
import { arranged, layoutIn, sideOf, spectrumHeight, type PictureSlot } from './layout';

const ONE: PictureSlot[] = [
  { kind: 'data', model: 0 },
  { kind: 'model', model: 0 },
  { kind: 'residual', model: 0 },
];
const PART: PictureSlot[] = [ONE[0], { kind: 'model', model: 1 }, ONE[1], ONE[2]];
const TWO: PictureSlot[] = [
  ONE[0],
  ONE[1],
  { kind: 'model', model: 1 },
  ONE[2],
  { kind: 'residual', model: 1 },
];

const at = (cells: { row: number; column: number }[]) =>
  cells.map(({ row, column }) => `${row},${column}`);

describe('the places of the pictures of a board', () => {
  it('has those of one model in a row, the spectrum under them', () => {
    const { places, bar, residualBar, spectrum, alone } = arranged(ONE, false, true);
    expect(at(places)).toEqual(['1,1', '1,2', '1,3']);
    expect([bar.span, residualBar?.column, spectrum.row, spectrum.span, alone]).toEqual([
      2,
      3,
      3,
      3,
      true,
    ]);
  });

  it('has them two to a row in a narrow room, the spectrum beside the last', () => {
    const { places, bar, residualBar, spectrum } = arranged(ONE, false, false);
    expect(at(places)).toEqual(['1,1', '1,2', '3,1']);
    expect([bar.row, bar.span, residualBar?.row, residualBar?.column]).toEqual([2, 2, 4, 1]);
    expect(at([spectrum])).toEqual(['3,2']);
  });

  it('has the bar of a model beside that of its residuals, where they share a row', () => {
    const { places, bar, residualBar, spectrum } = arranged(PART, false, false);
    expect(at(places)).toEqual(['1,1', '1,2', '3,1', '3,2']);
    expect([at([bar, residualBar!]), bar.span, spectrum.row, spectrum.span]).toEqual([
      ['4,1', '4,2'],
      1,
      5,
      2,
    ]);
  });

  it('has the residuals of several models under them', () => {
    const { places, bar, residualBar, spectrum } = arranged(TWO, true, true);
    expect(at(places)).toEqual(['1,1', '1,2', '1,3', '3,2', '3,3']);
    expect([bar.span, residualBar?.column, residualBar?.span]).toEqual([3, 2, 2]);
    expect(at([spectrum])).toEqual(['3,1']);
  });

  it('has each of several models beside its residuals in a narrow room', () => {
    const { places, bar, residualBar, spectrum } = arranged(TWO, true, false);
    expect(at(places)).toEqual(['1,1', '3,1', '5,1', '3,2', '5,2']);
    expect(at([bar, residualBar!, spectrum])).toEqual(['6,1', '6,2', '1,2']);
  });
});

describe('the size of the maps', () => {
  it('fits all of them and the spectrum in the room', () => {
    for (const [width, height] of [
      [990, 770],
      [780, 560],
      [360, 640],
    ]) {
      const layout = layoutIn({ width, height }, ONE, false);
      const { side, columns } = layout;
      const wide = columns === 3;
      const spectrum = spectrumHeight({ width, height }, layout);
      const rows = wide ? 60 + side + 18 + spectrum : 2 * (60 + side) + 18;
      expect(rows).toBeLessThanOrEqual(height);
      expect((wide ? 3 : 2) * side).toBeLessThan(width);
    }
  });

  it('is not small for several models, which then do not all fit in the room', () => {
    const slots: PictureSlot[] = [
      ONE[0],
      ...[0, 1, 2].flatMap((model): PictureSlot[] => [
        { kind: 'model', model },
        { kind: 'residual', model },
      ]),
    ];
    expect(sideOf({ width: 440, height: 700 }, slots, true)).toEqual({ side: 194, wide: false });
    expect(sideOf({ width: 890, height: 700 }, slots, true).wide).toBe(true);
  });

  it('is that of the other views where a view rolls', () => {
    const room = { width: 990, height: 770 };
    expect(sideOf(room, ONE, false, true)).toEqual(sideOf(room, ONE, false));
  });
});
