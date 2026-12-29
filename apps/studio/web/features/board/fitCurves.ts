// The curves of a galaxy of a fit along its radius (see the server's
// /views/run-curves and /views/setup-curves), as the plots of a board: of
// the galaxy, its rotation (that of its components and the circular speeds
// of its mass), the dispersions and the light of its components; or of one
// of its components, its speeds along each direction, its dispersion and
// its light, in the colours that its parts have on its own screen; with
// their bands of 1 sigma, if they have any.
import { coloursOf, partsOf } from '@/entities/galaxy/colours';
import { massCurves, motionsOf } from '@/entities/galaxy/curves';
import type { Options } from '@/entities/library/schema';
import type { useRunCurves } from '@/shared/api/queries';
import type { Curve } from '@/shared/plot/curves';
import { changes, type CurvePlotted } from './views/CurvesView';

// The curves of a galaxy of a fit, by their names
export type FitCurves = NonNullable<ReturnType<typeof useRunCurves>[number]['data']>;

// What curves are of: a galaxy (its index), or a component of it, by name
export interface CurvesOf {
  galaxy: number;
  component: string | null;
}

// Curves, each with its band, if it has one
export function withBands(curves: Curve[], { low, high }: FitCurves): Curve[] {
  return curves.map((curve) =>
    low[curve.name] && high[curve.name]
      ? { ...curve, band: { low: low[curve.name], high: high[curve.name] } }
      : curve,
  );
}

// The plots of a galaxy (its options), or of a component of it, but of the
// curves that do not change with the radius
export function plotsOf(
  info: FitCurves,
  component: string | null,
  galaxy: Options,
): CurvePlotted[] {
  const { components, mass } = partsOf(galaxy);
  const colours = coloursOf(components);
  // The curves of a single component do not have its name
  const nameOf = (suffix: string) => suffix || (components[0]?.name ?? '');
  const isShown = (suffix: string) => component === null || nameOf(suffix) === component;
  const moving = (quantity: 'speed' | 'dispersion') =>
    motionsOf(info.curves, quantity)
      .filter((motion) => isShown(motion.component))
      .map(({ name, component: suffix, word, dash }): Curve => ({
        name,
        label:
          [
            component === null && components.length > 1 ? nameOf(suffix) : null,
            word === 'isotropic' ? null : word,
          ]
            .filter(Boolean)
            .join(', ') || quantity,
        colour: colours.get(nameOf(suffix)) ?? 'fg2',
        values: info.curves[name],
        dash,
      }));
  const light = Object.keys(info.curves)
    .filter((name) => /^density(_[^:]*)?$/.test(name) && isShown(name.slice('density_'.length)))
    .map((name): Curve => ({
      name,
      label: nameOf(name.slice('density_'.length)) || 'light',
      colour: colours.get(nameOf(name.slice('density_'.length))) ?? 'fg2',
      values: info.curves[name],
    }));
  const speeds = component === null ? massCurves(info, colours, coloursOf(mass)) : moving('speed');
  const plots: CurvePlotted[] = [
    { title: component === null ? 'Rotation' : 'Speed', unit: 'km/s', log: false, curves: speeds },
    { title: 'Dispersion', unit: 'km/s', log: false, curves: moving('dispersion') },
    { title: 'Light', unit: '', log: true, curves: light },
  ];
  return plots.map((plot) => ({ ...plot, curves: withBands(plot.curves, info).filter(changes) }));
}
