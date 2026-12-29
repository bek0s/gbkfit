// The curves of a galaxy along its radius (see the server's
// /views/galaxy), by their names: which component and which direction each
// is of, and those of the circular speeds of its mass.
import type { GalaxyRender } from '@/shared/api/queries';
import type { Curve } from '@/shared/plot/CurvePlot';

// The circular speeds of the mass of a render: in all (and in Newtonian
// gravity, if it differs), of each mass component (in its colour: see
// massColours), with the rotation of its components over them (each in
// the colour of its component)
export function massCurves(
  render: Pick<GalaxyRender, 'curves'>,
  colours: Map<string, string>,
  massColours: Map<string, string>,
): Curve[] {
  const curves: Curve[] = [];
  const names = Object.keys(render.curves);
  const own = (name: string, family: string) =>
    name === family ? '' : name.slice(family.length + 1);
  const masses = names.filter((n) => n.startsWith('vcirc_'));
  // (of one mass component, its curve is that of all)
  for (const name of masses.length > 1 ? masses : []) {
    curves.push({
      name,
      label: own(name, 'vcirc'),
      colour: massColours.get(own(name, 'vcirc')) ?? 'muted',
      values: render.curves[name],
      dash: '5 4',
    });
  }
  if (render.curves.vnewton && differs(render.curves.vnewton, render.curves.vcirc)) {
    curves.push({
      name: 'vnewton',
      label: 'Newtonian',
      colour: 'muted',
      values: render.curves.vnewton,
      dash: '2 3',
    });
  }
  if (render.curves.vcirc)
    curves.push({
      name: 'vcirc',
      label: 'circular speed',
      colour: 'fg',
      values: render.curves.vcirc,
      width: 2.4,
    });
  // (of the components that rotate: not e.g. a cone that flows out only)
  for (const name of names.filter(
    (n) =>
      (n === 'rotation' || n.startsWith('rotation_')) &&
      render.curves[n].some((v) => v !== null && v !== 0),
  )) {
    const component = own(name, 'rotation');
    curves.push({
      name,
      label: `rotation of ${component || 'the component'}`,
      colour: colours.get(component) ?? 'fg2',
      values: render.curves[name],
      width: 1.4,
    });
  }
  return curves;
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

// The directions of speeds and dispersions, in words and dashes
const DIRECTIONS: Record<string, { word: string; dash?: string }> = {
  tan: { word: 'tangential' },
  rad: { word: 'radial', dash: '5 3' },
  ver: { word: 'vertical', dash: '2 3' },
  away: { word: 'away from the plane', dash: '7 2 1 2' },
  out: { word: 'outward', dash: '1 3' },
  los: { word: 'along the line of sight', dash: '8 3' },
};

// (a curve's name: its family, its component's suffix and its direction,
// e.g. 'speed_gas:rad'; of one component without a name, 'speed:rad')
export function parseCurve(
  name: string,
  family: string,
): { component: string; direction: string | null } | null {
  if (name !== family && !name.startsWith(`${family}_`) && !name.startsWith(`${family}:`))
    return null;
  const [head, direction] = name.split(':');
  return {
    component: head === family ? '' : head.slice(family.length + 1),
    direction: direction ?? null,
  };
}

// The curves of the speeds along each direction, or of the dispersion, of
// the components of a galaxy among its curves (see the server's
// /views/galaxy): the component each is of ('' of one without a name), and
// its direction, in words and in its dash
export function motionsOf(
  curves: GalaxyRender['curves'],
  quantity: 'speed' | 'dispersion',
): { name: string; component: string; word: string; dash?: string }[] {
  return Object.keys(curves).flatMap((name) => {
    const parsed = parseCurve(name, quantity);
    if (parsed === null) return [];
    // (a dispersion along directions: the isotropic one is not given)
    const direction = parsed.direction ?? (quantity === 'dispersion' ? null : 'tan');
    return [
      {
        name,
        component: parsed.component,
        word: direction ? (DIRECTIONS[direction]?.word ?? direction) : 'isotropic',
        dash: direction ? DIRECTIONS[direction]?.dash : undefined,
      },
    ];
  });
}
