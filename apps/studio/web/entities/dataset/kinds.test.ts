import { describe, expect, it } from 'vitest';
import { KIND } from './testDraft';

describe('the maps of a dataset of moments', () => {
  it("are the data items of the library's type, in its order, with its titles", () => {
    expect(KIND.moments.slots).toEqual([
      { key: 'moment0', title: 'Moment 0', quantity: 'Intensity', colours: 'sequential' },
      { key: 'moment1', title: 'Moment 1', quantity: 'Velocity', colours: 'median' },
      { key: 'h3', title: 'Gauss-Hermite h3', quantity: undefined, colours: 'zero' },
    ]);
  });
});
