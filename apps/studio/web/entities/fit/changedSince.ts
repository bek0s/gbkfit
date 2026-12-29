// What changed in the recipe of a fit since one of its runs, in words; and
// whether its runs still share their data and their model.
import { useMemo } from 'react';
import { useLibrary } from '@/entities/library/queries';
import { useProject } from '@/entities/project/queries';
import { useRecipeChanges } from '@/entities/run/queries';
import { hasResult, isGoing, nameOf } from '@/entities/run/states';
import type { AnyRun } from '@/shared/api/contract';
import { changeTexts, type ChangeTexts } from './changes';

// The texts of what changed in the recipe of a setup since a run (null: of
// none); null until known, and if either cannot be read
export function useChangeTexts(
  project: string,
  setup: string,
  since: string | null,
): ChangeTexts | null {
  const changes = useRecipeChanges(project, setup, since, usePieceTimes(project)).data;
  const schema = useLibrary().data?.options_schema;
  return useMemo(
    () => (changes && schema ? changeTexts(changes, schema) : null),
    [changes, schema],
  );
}

// When the pieces of a project last changed: with those that a setup names,
// its recipe does
function usePieceTimes(project: string): string {
  return JSON.stringify(useProject(project).data?.modified ?? {});
}

// What the runs of a fit share is its data and its model: these sections of
// its recipe (the others can differ)
const SHARED = [
  'datasets',
  'galaxies',
  'lenses',
  'observations',
  'seen',
  'likelihoods',
  'depth_order',
];

export interface SharedChanges {
  // (the name of the run whose data and model the next ones have)
  since: string;
  // What changed in them since, as short texts
  changed: string[];
}

// The last run of a fit (its setup) that has a result, or that waits or
// runs, and what changed since in the data and the model that its next runs
// would have (null: it has no such run)
export function useSharedChanges(
  project: string,
  setup: string,
  runs: AnyRun[],
): SharedChanges | null {
  const last = runs.findLast((run) => hasResult(run) || isGoing(run));
  const changes = useRecipeChanges(project, setup, last?.run ?? null, usePieceTimes(project)).data;
  const schema = useLibrary().data?.options_schema;
  const since = last && nameOf(last).toLowerCase();
  return useMemo(() => {
    if (since === undefined) return null;
    const shared = changes?.filter((change) => SHARED.includes(String(change.path[0]))) ?? [];
    return {
      since,
      changed: shared.length > 0 && schema ? changeTexts(shared, schema).short : [],
    };
  }, [since, changes, schema]);
}
