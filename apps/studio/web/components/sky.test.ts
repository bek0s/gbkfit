import { describe, expect, it } from 'vitest';
import { fieldOf, frameAbout, frameOf, overlap } from './sky';

describe('the pixels of an array on the sky', () => {
  it('are known from its step and reference pixel', () => {
    expect(frameOf([-2, 2, 5], [3, 4, 0])).toEqual({ step: [-2, 2], rpix: [3, 4] });
  });

  it('are not known without them', () => {
    expect(frameOf(null, [3, 4])).toBeNull();
    expect(frameOf([2, 2], undefined)).toBeNull();
    expect(frameOf([0, 2], [3, 4])).toBeNull();
  });
});

describe('the field of a map', () => {
  it('is about the centre that its frame is made about', () => {
    const frame = frameAbout([343, -294], 0.5, [21, 11]);
    expect(frame).toEqual({ step: [0.5, 0.5], rpix: [10 - 686, 5 + 588] });
    expect(fieldOf(frame, [21, 11])).toEqual({ centre: [343, -294], size: [10.5, 5.5] });
  });

  it('may have no sky in common with another', () => {
    const at = (x: number, y: number) => ({ centre: [x, y] as [number, number], size: [10, 20] as [number, number] });
    expect(overlap(at(0, 0), at(9, 0))).toBe(true);
    expect(overlap(at(0, 0), at(11, 0))).toBe(false);
    expect(overlap(at(0, 0), at(9, -21))).toBe(false);
  });
});
