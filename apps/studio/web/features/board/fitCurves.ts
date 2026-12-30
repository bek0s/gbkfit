// The curves of a galaxy of a fit along its radius, as the plots of a board.
//
// A galaxy has a plot of its rotation, with the speeds of its components and the circular speeds of
// its mass, one of the dispersions and one of the light of its components. A single component has a
// plot of its speeds along each direction, one of its dispersion and one of its light.
//
// The parts have the colours that they have on the screen of the galaxy. Curves with errors have a
// band of 1 sigma.
import { coloursOf, partsOf } from '@/entities/galaxy/colours';
import { curvesOf, drawnAs, massCurves, motionsOf } from '@/entities/galaxy/curves';
import type { SetupCurves, Curve as RadialCurve } from '@/shared/api/contract';
import type { Options } from '@/shared/lib/options';
import type { Curve } from '@/shared/plot/curves';
import { changes, type CurvePlotted } from './views/CurvesView';

// What the curves are of: a galaxy, by its index, or a component of it, by its name
export interface CurvesOf {
  galaxyIndex: number;
  component: string | null;
}

// The plots of a galaxy, given by its options, or of one of its components. Curves that do not
// change with the radius are left out.
export function plotsOf(
  { curves }: SetupCurves,
  component: string | null,
  galaxy: Options,
): CurvePlotted[] {
  const { components, mass } = partsOf(galaxy);
  const colours = coloursOf(components);
  // The curves of an only component do not have its name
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
