// The profiles of a galaxy along its radius: speeds, dispersions, densities or orientations. A
// curve has the colour of its component, and its dash says the direction. The library gives the
// curves (see its GalaxyFunctions). The radius runs along a disk, from the apex of a cone, or from
// the axis of a spheroid.
import { componentName, componentsOf } from '@/entities/galaxy/components';
import { circularSpeeds, curvesOf, drawnAs, motionsOf } from '@/entities/galaxy/curves';
import type { GalaxyCurves, Curve as RadialCurve } from '@/shared/api/contract';
import type { Options } from '@/shared/lib/options';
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
  drawn: GalaxyCurves;
  quantity: ProfileQuantity;
  options: Options;
  // The colours of the components and of the parts of the mass, by name, and the radii of the rings
  // to mark
  colours: Map<string, string>;
  massColours: Map<string, string>;
  rings: number[] | null;
}) {
  const components = componentsOf(options);
  // If the galaxy has a single component without a name, its curves have no name either
  const nameOf = ({ component }: RadialCurve) =>
    component ?? (components.length ? componentName(components[0], 0) : 'component');
  const colourOf = (curve: RadialCurve) => colours.get(nameOf(curve)) ?? 'fg2';
  const curves: Curve[] = [];
  const all = drawn.curves;
  let unit = 'km/s';
  if (quantity === 'speed' || quantity === 'dispersion') {
    // The circular speeds are drawn first, so under the other curves. A component that the mass
    // moves rotates at the circular speed, and its curve would otherwise be hidden.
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
    // Densities can have different units, e.g. of gas and of starlight, so each is divided by its
    // peak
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
    // The position angle is a solid line, the inclination a dashed one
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
      radius={drawn.radii}
      rings={rings}
      unit={unit}
      empty={empty[quantity]}
      isLog={quantity === 'density'}
    />
  );
}
