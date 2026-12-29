// What differs between the recipes of the results of a comparison, as the
// rows of a table: the pieces of their models, their fitters and the
// options of these; and of one model, whether its parameters are set the
// same (their starts, limits, priors, and which are free).
import { useMemo } from 'react';
import { plainText } from '@/entities/fit/changes';
import { useDefs } from '@/entities/library/queries';
import {
  choicesOf,
  isObject,
  memberOf,
  optionTitle,
  propertiesOf,
  titleOf,
  type Defs,
  type Options,
  type Schema,
} from '@/entities/library/schema';
import { usePieces } from '@/entities/piece/queries';
import { useManifests, useRunProductTexts } from '@/shared/api/queries';
import type { CompareResult } from './results';

interface Difference {
  title: string;
  // (null: a recipe has no such thing)
  values: (string | null)[];
}

// (the recipe of a run as it ran, and where its pieces were from: their
// files, that of the setup itself of those in place; null: not read)
export interface RecipeOf {
  title: string;
  config: Options | null;
  sources: Record<string, unknown> | null;
}

const PIECES = [
  ['galaxies', 'Galaxies'],
  ['lenses', 'Lenses'],
  ['observations', 'Observations'],
] as const;

export function useDifferences(results: CompareResult[]): Difference[] {
  const defs = useDefs();
  const runs = results.map((result) => result.run);
  const configs = usePieces(
    useManifests(runs).map((manifest, i) => {
      const config = manifest?.products.find((product) => product.kind === 'config');
      return config ? `${runs[i]}/${String(config.path)}` : null;
    }),
  );
  const setups = useRunProductTexts(runs, 'setup');
  const recipes = results.map((result, i): RecipeOf => ({
    title: result.short,
    config: isObject(configs[i]) ? configs[i] : null,
    sources: setups[i] ? (JSON.parse(setups[i]) as Record<string, unknown>) : null,
  }));
  const key = JSON.stringify(recipes);
  return useMemo(() => differencesOf(JSON.parse(key) as RecipeOf[], defs), [key, defs]);
}

// The rows in which the recipes differ (none until all are read): of the
// options of a fitter, those that have it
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
    values: recipes.map(({ sources }) => namesOf(sources, section)),
  })).filter(({ values }) => isMixed(values));
  // (of one model: others have other parameters)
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
    // (as the first of those set so)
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

// The pieces of a section of a recipe, by the names of their files (null:
// it has none)
function namesOf(sources: RecipeOf['sources'], section: string): string | null {
  const files = Array.isArray(sources?.[section]) ? sources[section] : [];
  return (
    files
      .map((file) =>
        typeof file !== 'string' || file === sources?.file
          ? 'in the fit'
          : (file.split('/').pop() ?? file).replace(/\.(yaml|json)$/, ''),
      )
      .join(', ') || null
  );
}

// The value of an option of a fitter as text: its default, if it is not
// given, and of none, what that does
function optionText(value: unknown, node: Schema): string {
  const given = value ?? node.default ?? null;
  if (given === null && typeof node.unset === 'string') return node.unset;
  return (
    choicesOf(node)?.find((choice) => choice.value === given)?.title ?? plainText(given) ?? 'set'
  );
}
