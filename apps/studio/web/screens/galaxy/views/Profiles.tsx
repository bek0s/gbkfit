// The profiles of a galaxy along its radius, as one view draws them all
// (see Views): the speeds of its components along each direction they
// move in (the circular speeds of its mass under them, dashed), their
// dispersion (along each direction, of one that is not isotropic), their
// density (each relative to its peak, on a logarithmic axis: densities of
// different units, e.g. of gas and of starlight, side by side), and their
// orientation (their position angle and inclination). Each curve is in the
// colour of its component, and its dash says its direction (the key gives
// the two apart). The library gives them (see its GalaxyFunctions): of a
// disk along its radius, of a cone from its apex, of a spheroid from its
// axis.
import { componentName, componentsOf } from '@/entities/galaxy/components';
import { circularSpeeds, curvesOf, drawnAs, motionsOf } from '@/entities/galaxy/curves';
import type { Options } from '@/entities/library/schema';
import type { GalaxyCurves, Curve as RadialCurve } from '@/shared/api/contract';
import { CurvePlot } from '@/shared/plot/CurvePlot';
import type { Curve } from '@/shared/plot/curves';

export type ProfileQuantity = 'speed' | 'dispersion' | 'density' | 'orientation';

export const PROFILE_QUANTITIES: { value: ProfileQuantity; label: string }[] = [
  { value: 'speed', label: 'Speed' },
  { value: 'dispersion', label: 'Dispersion' },
  { value: 'density', label: 'Density' },
  { value: 'orientation', label: 'Orientation' },
];

export function Profiles({
  drawn,
  quantity,
  options,
  colours,
  massColours,
  rings,
}: {
  drawn: GalaxyCurves | undefined;
  quantity: ProfileQuantity;
  options: Options;
  // The colour of each component and of each part of the mass, by name,
  // and the rings to mark
  colours: Map<string, string>;
  massColours: Map<string, string>;
  rings: number[] | null;
}) {
  const components = componentsOf(options);
  // (one component without a name: its curves are named after none)
  const nameOf = ({ component }: RadialCurve) =>
    component ?? (components.length ? componentName(components[0], 0) : 'component');
  const colourOf = (curve: RadialCurve) => colours.get(nameOf(curve)) ?? 'fg2';
  const curves: Curve[] = [];
  const all = drawn?.curves ?? [];
  let unit = 'km/s';
  if (quantity === 'speed' || quantity === 'dispersion') {
    // (the circular speeds under the others: a component that the mass
    // moves turns at them)
    if (quantity === 'speed') {
      const { total, parts } = circularSpeeds(all);
      if (total)
        curves.push({
          ...drawnAs(total),
          label: 'circular speed of the mass',
          colour: 'fg',
          width: 2.4,
        });
      for (const curve of parts) {
        const component = curve.component ?? '';
        curves.push({
          ...drawnAs(curve),
          label: `mass of ${component}`,
          colour: massColours.get(component) ?? 'muted',
          dash: '8 3 2 3',
          width: 1.2,
        });
      }
    }
    for (const { curve, word, dash } of motionsOf(all, quantity)) {
      curves.push({
        ...drawnAs(curve),
        label: `${nameOf(curve)} · ${word}`,
        group: nameOf(curve),
        meaning: word,
        colour: colourOf(curve),
        dash,
      });
    }
  } else if (quantity === 'density') {
    // (each relative to its peak)
    unit = 'relative to its peak';
    for (const curve of curvesOf(all, 'density')) {
      const peak = Math.max(0, ...curve.values.filter((v) => v !== null));
      if (peak <= 0) continue;
      curves.push({
        ...drawnAs(curve),
        label: nameOf(curve),
        group: nameOf(curve),
        colour: colourOf(curve),
        values: curve.values.map((v) => (v === null ? null : v / peak)),
      });
    }
  } else {
    // (the position angle, and the inclination dashed, of each component)
    unit = '°';
    for (const curve of curvesOf(all, 'orientation')) {
      const incl = curve.direction === 'incl';
      const meaning = incl ? 'inclination' : 'position angle';
      curves.push({
        ...drawnAs(curve),
        label: `${nameOf(curve)} · ${meaning}`,
        group: nameOf(curve),
        meaning,
        colour: colourOf(curve),
        dash: incl ? '5 3' : undefined,
      });
    }
  }
  const empty: Record<ProfileQuantity, string> = {
    speed: 'No speeds',
    dispersion: 'No dispersion',
    density: 'No densities',
    orientation: 'No orientation',
  };
  return (
    <CurvePlot
      curves={curves}
      radius={drawn?.radii ?? []}
      rings={rings}
      unit={unit}
      empty={drawn ? empty[quantity] : 'Rendering…'}
      isLog={quantity === 'density'}
    />
  );
}
