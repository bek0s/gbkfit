// The differences between the recipes of the results of a comparison, as rows of a table. They are
// the pieces of the models, the fitters and their options. If all results have the same model, they
// are also the settings of the parameters: their start values, limits and priors, and which are
// free.
import { useMemo } from 'react';
import { plainText } from '@/entities/fit/changes';
import { useDefs } from '@/entities/library/queries';
import {
  choicesOf,
  memberOf,
  optionTitle,
  propertiesOf,
  titleOf,
  type Defs,
  type Schema,
} from '@/entities/library/schema';
import type { RunDetail } from '@/shared/api/contract';
import { isObject, type Options } from '@/shared/lib/options';
import type { Known } from './results';

interface Difference {
  title: string;
  // A value is null if the recipe has no such thing
  values: (string | null)[];
}

// The recipe of a run as it ran, and the names of the pieces that it used. `config` is null while
// it is read.
export interface RecipeOf {
  title: string;
  config: Options | null;
  sources: RunDetail['sources'];
}

const NO_SOURCES: RecipeOf['sources'] = { galaxies: [], lenses: [], observations: [] };

const PIECES = [
  ['galaxies', 'Galaxies'],
  ['lenses', 'Lenses'],
  ['observations', 'Observations'],
] as const;

export function useDifferences(known: Known[]): Difference[] {
  const defs = useDefs();
  const recipes = known.map(({ result, detail }): RecipeOf => ({
    title: result.short,
    config: detail?.recipe ?? null,
    sources: detail?.sources ?? NO_SOURCES,
  }));
  const key = JSON.stringify(recipes);
  return useMemo(() => differencesOf(JSON.parse(key) as RecipeOf[], defs), [key, defs]);
}

// The rows in which the recipes differ. There are none until all recipes are read. A row of an
// option of a fitter compares only the fitters that have the option.
export function differencesOf(recipes: RecipeOf[], defs: Defs | undefined): Difference[] {
  const configs = recipes.flatMap(({ config }) => (config ? [config] : []));
  if (configs.length < Math.max(2, recipes.length)) return [];
  const fitters = configs.map(({ fitter }) => (isObject(fitter) ? fitter : {}));
  const nodes = fitters.map((fitter) => propertiesOf(memberOf(defs, 'fitter', fitter.type)));
  const options = [...new Set(nodes.flatMap((node) => Object.keys(node)))].filter(
    (option) => option !== 'type',
  );
  const pieces = PIECES.map(([section, title]) => ({
    title,
    values: recipes.map(({ sources }) => namesOf(sources[section])),
  })).filter(({ values }) => isMixed(values));
  // Settings are compared only within one model, as other models have other parameters
  const settings =
    pieces.length === 0 ? configs.map(({ params }) => JSON.stringify(params ?? null)) : [];
  return [
    ...pieces,
    ...[
      {
        title: 'Fitter',
        values: fitters.map((fitter) =>
          typeof fitter.type === 'string' ? titleOf(defs, 'fitter', fitter.type) : null,
        ),
      },
    ].filter(({ values }) => isMixed(values)),
    ...options
      .map((option) => ({
        title: optionTitle(nodes.find((node) => option in node)?.[option], option),
        values: nodes.map((node, i) =>
          option in node ? optionText(fitters[i][option], node[option]) : null,
        ),
      }))
      .filter(({ values }) => isMixed(values.filter((value) => value !== null))),
    // A result with the same settings as an earlier one names the first of these
    ...(isMixed(settings)
      ? [
          {
            title: 'Parameters',
            values: settings.map((setting, i) =>
              settings.indexOf(setting) === i
                ? 'its own'
                : `as ${recipes[settings.indexOf(setting)].title}`,
            ),
          },
        ]
      : []),
  ];
}

const isMixed = (values: unknown[]) => new Set(values).size > 1;

// The names of the items in a section of a recipe. Null if there are none.
function namesOf(pieces: (string | null)[]): string | null {
  return pieces.map((name) => name ?? 'in the fit').join(', ') || null;
}

// The value of an option of a fitter as text. If it is not given, it is the default, or, if there
// is none, what the fitter then does.
function optionText(value: unknown, node: Schema): string {
  const given = value ?? node.default ?? null;
  if (given === null && typeof node.unset === 'string') return node.unset;
  return (
    choicesOf(node)?.find((choice) => choice.value === given)?.title ?? plainText(given) ?? 'set'
  );
}
