// The flux scales of a fit that are solved from the data. The library suggests a solve for each,
// and the fit's own layer has it.
import { isObject, type Options } from '@/shared/lib/options';
import { leftoverKeys, ownProperties, withOwnProperty } from './layers';

// Whether a parameter is a flux scale that has no value yet
export function needsSolve(param: { properties: Options; solve: Options | null }): boolean {
  return param.solve !== null && Object.keys(param.properties).length === 0;
}

// The setup with a solve for each flux scale that needs one, and without the solves of flux scales
// that no longer exist. If nothing changes, it is the same object.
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
