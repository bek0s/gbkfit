import { describe, expect, it } from 'vitest';
import { rangeOfBoth } from './skyMap';

describe('the range of two maps', () => {
  it('spans both, and is that of neither without one', () => {
    expect(rangeOfBoth([-1, 5], [0, 7])).toEqual([-1, 7]);
    expect(rangeOfBoth(null, [0, 7])).toBeNull();
  });
});
