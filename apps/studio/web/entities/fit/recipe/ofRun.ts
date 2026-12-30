// Copies values and options from the recipe of an earlier run into a setup. In the recipe of a run
// one layer has the properties of all parameters, and the options of the fitter are given.
import { hashKey } from '@tanstack/react-query';
import { keyName } from '@/entities/parameter/param';
import { withNames } from '@/entities/parameter/ties';
import { isObject, withKey, type Options } from '@/shared/lib/options';
import { ownProperties, withOwnProperty } from './layers';

// The setup with the properties that a run had for the same parameters, in the fit's own layer.
// `names` are the parameters of the setup. A tie to a parameter that the setup does not have is
// left out.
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

// The setup with the fitter and the bootstrap of a run. If the setup uses a fitter of the project
// (`shared`) with the same options, it keeps the name of this fitter.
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
