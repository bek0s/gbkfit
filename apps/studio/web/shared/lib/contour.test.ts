import { describe, expect, it } from 'vitest';
import { contourPath, widthAt } from './contour';

// The ends of the segments of a path, each with its first end first in the order of x, then y
const segmentsOf = (path: string) =>
  path
    .split('M')
    .slice(1)
    .map((segment) =>
      segment
        .split('L')
        .map((end) => end.split(' ').map(Number))
        .toSorted(([ax, ay], [bx, by]) => ax - bx || ay - by),
    );

describe('the contour of a map', () => {
  it('is around a peak, where the level falls between the centres of the pixels', () => {
    const peak = [
      [0, 0, 0],
      [0, 4, 0],
      [0, 0, 0],
    ];
    // The peak is at 1.5, 1.5; a level of a quarter of it, three quarters of a pixel from there
    expect(segmentsOf(contourPath(peak, 1))).toEqual([
      [
        [0.75, 1.5],
        [1.5, 2.25],
      ],
      [
        [1.5, 2.25],
        [2.25, 1.5],
      ],
      [
        [0.75, 1.5],
        [1.5, 0.75],
      ],
      [
        [1.5, 0.75],
        [2.25, 1.5],
      ],
    ]);
  });

  it('is drawn with the first row of the map at the bottom', () => {
    expect(
      segmentsOf(
        contourPath(
          [
            [2, 2],
            [2, 2],
            [0, 0],
          ],
          1,
        ),
      ),
    ).toEqual([
      [
        [0.5, 1],
        [1.5, 1],
      ],
    ]);
  });

  it('is none of a level that the map does not cross', () => {
    expect(
      contourPath(
        [
          [1, 2],
          [3, 4],
        ],
        5,
      ),
    ).toBe('');
    expect(contourPath([], 1)).toBe('');
  });

  it('goes about the two low corners of a saddle whose middle is above the level', () => {
    // Its middle is at 2; the low corners are the last of the first row and the first of the last
    const saddle = [
      [4, 0],
      [0, 4],
    ];
    expect(segmentsOf(contourPath(saddle, 1))).toEqual([
      [
        [1.25, 1.5],
        [1.5, 1.25],
      ],
      [
        [0.5, 0.75],
        [0.75, 0.5],
      ],
    ]);
    // and about the two high ones, if its middle is below it
    expect(segmentsOf(contourPath(saddle, 3))).toEqual([
      [
        [0.5, 1.25],
        [0.75, 1.5],
      ],
      [
        [1.25, 0.5],
        [1.5, 0.75],
      ],
    ]);
  });
});

describe('the width of a profile at a level', () => {
  it('is between where it falls below it on either side of its peak', () => {
    expect(widthAt([0, 2, 4, 2, 0], 2)).toEqual([1, 3]);
    expect(widthAt([0, 4, 0], 1)).toEqual([0.25, 1.75]);
    // A second peak is not of the first
    expect(widthAt([0, 4, 0, 3, 0], 2)).toEqual([0.5, 1.5]);
  });

  it('ends with the profile, or where it is not known', () => {
    expect(widthAt([4, 3, 1], 2)).toEqual([0, 1.5]);
    expect(widthAt([null, 4, 3, null], 2)).toEqual([1, 2]);
  });

  it('is none of a level above its peak', () => {
    expect(widthAt([0, 1, 0], 2)).toBeNull();
    expect(widthAt([null, null], 0)).toBeNull();
  });
});
