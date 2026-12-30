import { describe, expect, it } from 'vitest';
import {
  directionOf,
  fieldOf,
  frameAbout,
  frameOf,
  offsetText,
  overlap,
  pixelOf,
  pixelRatio,
  skyAlong,
  skyOf,
} from './sky';

describe('the pixels of an array on the sky', () => {
  it('are known from its step and reference pixel', () => {
    expect(frameOf([-2, 2, 5], [3, 4, 0])).toEqual({ step: [-2, 2], rpix: [3, 4], rota: 0 });
  });

  it('are not known without them', () => {
    expect(frameOf(null, [3, 4])).toBeNull();
    expect(frameOf([2, 2], undefined)).toBeNull();
    expect(frameOf([0, 2], [3, 4])).toBeNull();
  });
});

describe('pixels that are not square', () => {
  const frame = { step: [6, 3] as [number, number], rpix: [0, 0] as [number, number], rota: 0 };

  it('have a ratio on the sky', () => {
    expect(pixelRatio(frame)).toBe(0.5);
    expect(pixelRatio(null)).toBe(1);
  });

  it('turn a position angle', () => {
    // At 45 degrees on the sky, the direction goes twice as many pixels up as across
    const [dx, dy] = directionOf(45, frame);
    expect(dy / dx).toBeCloseTo(-2);
    expect(Math.hypot(dx, dy)).toBeCloseTo(1);
    const [ex, ey] = directionOf(45, null);
    expect(ey / ex).toBeCloseTo(-1);
  });

  it('span more sky along their longer side', () => {
    expect(skyAlong(directionOf(0, frame), frame)).toBeCloseTo(3);
    expect(skyAlong(directionOf(90, frame), frame)).toBeCloseTo(6);
    expect(skyAlong([1, 0], null)).toBe(1);
  });
});

describe('pixels turned on the sky', () => {
  // The y axis of the pixels has a position angle of 30 degrees
  const frame = frameOf([0.5, 0.5], [10, 20], 30)!;

  it('have the direction of their y axis at their rotation', () => {
    const [dx, dy] = directionOf(30, frame);
    expect(dx).toBeCloseTo(0);
    expect(dy).toBeCloseTo(1);
  });

  it('are where the library has them (sky_to_pixel)', () => {
    // The position is 2 arcsec along the y axis, which is 4 pixels up
    const angle = Math.PI / 6;
    const [x, y] = pixelOf([-2 * Math.sin(angle), 2 * Math.cos(angle)], frame);
    expect(x).toBeCloseTo(10);
    expect(y).toBeCloseTo(24);
    const [sx, sy] = skyOf([x, y], frame);
    expect(sx).toBeCloseTo(-1);
    expect(sy).toBeCloseTo(Math.sqrt(3));
  });
});

describe('an offset in words', () => {
  it('has as many digits, and all of its whole arcseconds', () => {
    expect(offsetText([1.2345, -67.89])).toBe('(1.23″, −67.9″)');
    expect(offsetText([1014.4, -1672.6])).toBe('(1014″, −1673″)');
    expect(offsetText([1014.4, 0], 4)).toBe('(1014″, 0″)');
    expect(offsetText([-1e-12, 0])).toBe('(0″, 0″)');
  });
});

describe('the field of a map', () => {
  it('is about the centre that its frame is made about', () => {
    const frame = frameAbout([343, -294], 0.5, [21, 11]);
    expect(frame).toEqual({ step: [0.5, 0.5], rpix: [10 - 686, 5 + 588], rota: 0 });
    expect(fieldOf(frame, [21, 11])).toEqual({ centre: [343, -294], size: [10.5, 5.5] });
  });

  it('may have no sky in common with another', () => {
    const at = (x: number, y: number) => ({
      centre: [x, y] as [number, number],
      size: [10, 20] as [number, number],
    });
    expect(overlap(at(0, 0), at(9, 0))).toBe(true);
    expect(overlap(at(0, 0), at(11, 0))).toBe(false);
    expect(overlap(at(0, 0), at(9, -21))).toBe(false);
  });
});
