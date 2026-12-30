import { describe, expect, it } from 'vitest';
import { fieldsOf, magnificationOf, raysOf } from './deflection';
import type { LensDrawing } from './queries';

// A lens of constant convergence. It deflects a point by the convergence times the position of the
// point.
function sheet(kappa: number, size = 21): LensDrawing {
  const half = 2;
  const at = (k: number) => kappa * (-half + (2 * half * k) / (size - 1));
  const alpha = (of: (i: number, j: number) => number) =>
    Array.from({ length: size * size }, (_, k) => of(k % size, Math.floor(k / size)));
  return {
    half_width: half,
    centre: [0, 0],
    size,
    source_redshift: null,
    alphaX: alpha((i) => at(i)),
    alphaY: alpha((_, j) => at(j)),
    critical: [],
    caustics: [],
    left_out: [],
  };
}

describe('a lens that is a sheet of mass', () => {
  it('shoots a point back towards its centre', () => {
    const [x, y] = raysOf(sheet(0.5))(1, -0.4);
    expect(x).toBeCloseTo(0.5);
    expect(y).toBeCloseTo(-0.2);
  });

  it('has its convergence and its magnification everywhere', () => {
    const { kappa, mu } = fieldsOf(sheet(0.5));
    expect(kappa(0.3, 1.1)).toBeCloseTo(0.5);
    expect(mu(0.3, 1.1)).toBeCloseTo(4);
    expect(fieldsOf(sheet(2)).mu(0, 0)).toBeCloseTo(1);
  });

  it('magnifies a source by it', () => {
    const source = { x: 0, y: 0, size: 0.1 };
    expect(magnificationOf(sheet(0), source)).toBeCloseTo(1, 3);
    expect(magnificationOf(sheet(0.5), source)).toBeCloseTo(4, 2);
  });
});
