import { describe, expect, it } from 'vitest';
import { offsetTicks, pixelOffsetText, psfMapOf } from './psfMap';

// A map of 9 x 9 pixels that is dark, except for its centre and the given pixels
function drawn(pixel_scale: [number, number], bright: [x: number, y: number][] = []) {
  const values = new Float32Array(81);
  values[4 * 9 + 4] = 1;
  for (const [x, y] of bright) values[y * 9 + x] = 0.4;
  return { values, shape: [9, 9] as [number, number], pixel_scale };
}

describe('the map of a PSF', () => {
  it('is shown about its centre, out to its farthest light', () => {
    expect(psfMapOf(drawn([1, 1]), 'linear').shown).toEqual([2, 6, 2, 6]);
    expect(psfMapOf(drawn([1, 1], [[6, 4]]), 'linear').shown).toEqual([1, 7, 1, 7]);
    expect(psfMapOf(drawn([1, 1], [[0, 0]]), 'linear').shown).toEqual([0, 8, 0, 8]);
  });

  it('is a square on the sky of pixels that are not', () => {
    expect(psfMapOf(drawn([1, 2]), 'linear').shown).toEqual([1, 7, 2, 6]);
  });

  it('has its peak, its centre and its values on the scale', () => {
    const map = psfMapOf(drawn([1, 1], [[5, 4]]), 'linear');
    expect(map).toMatchObject({ peak: 1, centre: [4, 4], shape: [9, 9] });
    expect(map.values[4 * 9 + 5]).toBeCloseTo(0.4);
  });
});

describe('the offsets from the centre of a PSF', () => {
  it('are said with their sign, to a digit below the pixels', () => {
    expect(pixelOffsetText(6, 4, 0.5)).toBe('+1.00″');
    expect(pixelOffsetText(3, 4, 0.5)).toBe('−0.50″');
    expect(pixelOffsetText(4, 4, 20)).toBe('0″');
  });

  it('are round along the map, but for its end', () => {
    const shown = offsetTicks([0, 8], 4, 1, 300);
    expect(shown.find(({ offset }) => offset === 0)?.at).toBeCloseTo(0.5);
    expect(shown.every(({ at }) => at >= 0 && at < 0.96)).toBe(true);
  });
});
