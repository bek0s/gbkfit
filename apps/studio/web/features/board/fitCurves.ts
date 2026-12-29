// The curves of a galaxy of a fit along its radius, as the plots of a board: of
// the galaxy, its rotation (that of its components and the circular speeds
// of its mass), the dispersions and the light of its components; or of one
// of its components, its speeds along each direction, its dispersion and
// its light, in the colours that its parts have on its own screen; with
// their bands of 1 sigma, if they have any.
import { coloursOf, partsOf } from '@/entities/galaxy/colours';
import { curvesOf, drawnAs, massCurves, motionsOf } from '@/entities/galaxy/curves';
import type { Options } from '@/entities/library/schema';
import type { SetupCurves, Curve as RadialCurve } from '@/shared/api/contract';
import type { Curve } from '@/shared/plot/curves';
import { changes, type CurvePlotted } from './views/CurvesView';

// What curves are of: a galaxy (its index), or a component of it, by name
export interface CurvesOf {
  galaxyIndex: number;
  component: string | null;
}

// The plots of a galaxy (its options), or of a component of it, but of the
// curves that do not change with the radius
export function plotsOf(
  { curves }: SetupCurves,
  component: string | null,
  galaxy: Options,
): CurvePlotted[] {
  const { components, mass } = partsOf(galaxy);
  const colours = coloursOf(components);
  // The curves of a single component do not have its name
  const nameOf = (curve: RadialCurve) => curve.component ?? components[0]?.name ?? '';
  const isShown = (curve: RadialCurve) => component === null || nameOf(curve) === component;
  const colourOf = (curve: RadialCurve) => colours.get(nameOf(curve)) ?? 'fg2';
  const moving = (quantity: 'speed' | 'dispersion') =>
    motionsOf(curves, quantity)
      .filter(({ curve }) => isShown(curve))
      .map(({ curve, word, dash }): Curve => ({
        ...drawnAs(curve),
        label:
          [
            component === null && components.length > 1 ? nameOf(curve) : null,
            word === 'isotropic' ? null : word,
          ]
            .filter(Boolean)
            .join(', ') || quantity,
        colour: colourOf(curve),
        dash,
      }));
  const light = curvesOf(curves, 'density')
    .filter(isShown)
    .map((curve): Curve => ({
      ...drawnAs(curve),
      label: nameOf(curve) || 'light',
      colour: colourOf(curve),
    }));
  const speeds =
    component === null ? massCurves(curves, colours, coloursOf(mass)) : moving('speed');
  const plots: CurvePlotted[] = [
    { title: component === null ? 'Rotation' : 'Speed', unit: 'km/s', log: false, curves: speeds },
    { title: 'Dispersion', unit: 'km/s', log: false, curves: moving('dispersion') },
    { title: 'Light', unit: '', log: true, curves: light },
  ];
  return plots.map((plot) => ({ ...plot, curves: plot.curves.filter(changes) }));
}
