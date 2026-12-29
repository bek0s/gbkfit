// The flux scales of a fit that are solved from the data: each has the solve that the
// library offers for it, in the fit's own layer.
import { isObject, type Options } from '@/entities/library/schema';
import { leftoverKeys, ownProperties, withOwnProperty } from './layers';

// Whether a parameter is a flux scale that nothing gives a value yet
export function needsSolve(param: { properties: Options; solve: Options | null }): boolean {
  return param.solve !== null && Object.keys(param.properties).length === 0;
}

// The setup with each flux scale of its observations that needs one given its solve, and
// without the solves of the scales it no longer has; itself where nothing changes
export function withSolves(
  setup: Options,
  params: { name: string; properties: Options; solve: Options | null }[],
): Options {
  const own = ownProperties(setup);
  const unset = params.filter((p) => needsSolve(p) && !(p.name in own));
  const gone = leftoverKeys(setup, params).filter(
    (key) => key.endsWith('_flux_scale') && isObject(own[key]) && 'solve' in own[key],
  );
  const solved = unset.reduce(
    (next, p) => withOwnProperty(next, p.name, { solve: p.solve }),
    setup,
  );
  return gone.reduce((next, key) => withOwnProperty(next, key, undefined), solved);
}
