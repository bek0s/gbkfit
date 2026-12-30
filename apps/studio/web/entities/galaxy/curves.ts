// The curves of a galaxy along its radius, in the form that the plots need.
import type { Curve as RadialCurve } from '@/shared/api/contract';
import type { Curve } from '@/shared/plot/curves';

/** The curves of a family, e.g. 'rotation', in their order. */
export const curvesOf = (curves: RadialCurve[], family: string): RadialCurve[] =>
  curves.filter((curve) => curve.family === family);

/** A curve with its band, under the name that files use, e.g. 'speed_gas:rad'. */
export const drawnAs = ({
  family,
  component,
  direction,
  values,
  p16,
  p84,
}: RadialCurve): Pick<Curve, 'name' | 'values' | 'band'> => ({
  name: `${component === null ? family : `${family}_${component}`}${direction === null ? '' : `:${direction}`}`,
  values,
  band: p16 && p84 ? { low: p16, high: p84 } : undefined,
});

/** The circular speed of the whole mass, and that of each part of the mass. */
export function circularSpeeds(curves: RadialCurve[]): {
  total: RadialCurve | undefined;
  parts: RadialCurve[];
} {
  const speeds = curvesOf(curves, 'vcirc');
  return {
    total: speeds.find(({ component }) => component === null),
    parts: speeds.filter(({ component }) => component !== null),
  };
}

// The curves of the plot of the mass. They are the circular speed of the whole mass and of each
// part of the mass, and the rotation speeds of the components. If another theory of gravity is
// used, the Newtonian speed is there too. Each part and each component has its own colour.
export function massCurves(
  all: RadialCurve[],
  colours: Map<string, string>,
  massColours: Map<string, string>,
): Curve[] {
  const { total, parts: masses } = circularSpeeds(all);
  const newtonian = curvesOf(all, 'vnewton').find(({ values }) => differs(values, total?.values));
  // Only the components that rotate. A cone, for example, can have an outflow and no rotation.
  const rotations = curvesOf(all, 'rotation').filter(({ values }) =>
    values.some((v) => v !== null && v !== 0),
  );
  return [
    // With a single part of the mass, its curve is the same as the total
    ...(masses.length > 1 ? masses : []).map((curve): Curve => ({
      ...drawnAs(curve),
      label: curve.component ?? '',
      colour: massColours.get(curve.component ?? '') ?? 'muted',
      dash: '5 4',
    })),
    ...(newtonian
      ? [{ ...drawnAs(newtonian), label: 'Newtonian', colour: 'muted', dash: '2 3' }]
      : []),
    ...(total ? [{ ...drawnAs(total), label: 'circular speed', colour: 'fg', width: 2.4 }] : []),
    ...rotations.map((curve): Curve => ({
      ...drawnAs(curve),
      label: `rotation of ${curve.component ?? 'the component'}`,
      colour: colours.get(curve.component ?? '') ?? 'fg2',
      width: 1.4,
    })),
  ];
}

function differs(a: (number | null)[], b: (number | null)[] | undefined): boolean {
  if (!b) return true;
  return a.some(
    (v, i) =>
      v !== null &&
      b[i] !== null &&
      Math.abs(v - (b[i] as number)) > 1e-6 * Math.max(1, Math.abs(v)),
  );
}

// The words and the dashes for the directions of speeds and dispersions
const DIRECTIONS: Record<string, { word: string; dash?: string }> = {
  tan: { word: 'tangential' },
  rad: { word: 'radial', dash: '5 3' },
  ver: { word: 'vertical', dash: '2 3' },
  away: { word: 'away from the plane', dash: '7 2 1 2' },
  out: { word: 'outward', dash: '1 3' },
  los: { word: 'along the line of sight', dash: '8 3' },
};

/**
 * The curves of the speeds or of the dispersions of the components, each with its direction in
 * words and as a dash. A dispersion without a direction is isotropic.
 */
export function motionsOf(
  curves: RadialCurve[],
  quantity: 'speed' | 'dispersion',
): { curve: RadialCurve; word: string; dash?: string }[] {
  return curvesOf(curves, quantity).map((curve) => {
    const direction = curve.direction ?? (quantity === 'dispersion' ? null : 'tan');
    return direction === null
      ? { curve, word: 'isotropic' }
      : { curve, ...(DIRECTIONS[direction] ?? { word: direction }) };
  });
}
