// The flux scales of a fit, which are solved from the data by default. The server suggests a solve
// for each, and the fit's own layer has it.
import { isObject, type Options } from '@/shared/lib/options';
import type { SetupParam } from '../groups';
import { leftoverKeys, ownProperties, withOwnProperty } from './layers';

type Solvable = Pick<SetupParam, 'name' | 'properties' | 'solve' | 'is_solved_by_default'>;

// Whether a parameter is a flux scale that has no value yet
export function needsSolve(param: Solvable): boolean {
  return param.is_solved_by_default && Object.keys(param.properties).length === 0;
}

// The setup with a solve for each flux scale that needs one, and without the solves of flux scales
// that no longer exist. If nothing changes, it is the same object.
export function withSolves(setup: Options, params: Solvable[]): Options {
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
