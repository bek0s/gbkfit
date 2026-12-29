// What a new run takes of an earlier one, from the recipe of that: all is resolved in it,
// the properties of every parameter in one layer and the fitter in place.
import { hashKey } from '@tanstack/react-query';
import { isObject, withKey, type Options } from '@/entities/library/schema';
import { keyName } from '@/entities/parameter/param';
import { withNames } from '@/entities/parameter/ties';
import { ownProperties, withOwnProperty } from './layers';

// The setup with what a run had of the parameters that it has too, given the names of all
// its own, in the fit's own layer. A tie to a parameter that it has not is not taken.
export function withValuesOf(setup: Options, names: string[], recipe: Options): Options {
  const given =
    isObject(recipe.params) && isObject(recipe.params.properties) ? recipe.params.properties : {};
  const ofRun = new Set(Object.keys(given).map(keyName));
  const has = (name: string) => names.includes(keyName(name));
  const isKnown = (property: unknown) => {
    let known = true;
    if (typeof property === 'string')
      withNames(property, (name) => ((known &&= has(name) || !ofRun.has(keyName(name))), name));
    return known;
  };
  const taken = Object.entries(given).filter(([key, property]) => has(key) && isKnown(property));
  const before = Object.keys(ownProperties(setup)).filter((key) =>
    taken.some(([other]) => keyName(other) === keyName(key)),
  );
  const cleared = before.reduce((next, key) => withOwnProperty(next, key, undefined), setup);
  return taken.reduce((next, [key, property]) => withOwnProperty(next, key, property), cleared);
}

// The setup with the fitter and the bootstrap of a run. A fitter of the project, shared,
// stays if its options are the same.
export function withFitterOf(
  setup: Options,
  recipe: Options,
  shared: Options | null | undefined,
): Options {
  const isSame =
    typeof setup.fitter === 'string' &&
    isObject(shared) &&
    hashKey([shared]) === hashKey([recipe.fitter]);
  const next = isSame || recipe.fitter === undefined ? setup : { ...setup, fitter: recipe.fitter };
  return withKey(next, 'bootstrap', recipe.bootstrap ?? undefined);
}
