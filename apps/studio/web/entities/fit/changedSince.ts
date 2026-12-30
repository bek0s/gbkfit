// The changes of the recipe of a fit since one of its runs, as texts, and whether the runs of the
// fit still have the same data and model.
import { useMemo } from 'react';
import { useLibrary } from '@/entities/library/queries';
import { useProject } from '@/entities/project/queries';
import { useRecipeChanges } from '@/entities/run/queries';
import { nameInSentence } from '@/entities/run/names';
import { hasResult, isGoing } from '@/entities/run/states';
import type { AnyRun } from '@/shared/api/contract';
import { changeTexts, type ChangeTexts } from './changes';

// The changes of the recipe of a setup since a run, as texts; null until they are known, or if one
// of the recipes cannot be read. Nothing is read if `since` is null.
export function useChangeTexts(
  project: string,
  setup: string,
  since: string | null,
): ChangeTexts | null {
  const changes = useRecipeChanges(project, setup, since, useVersion(project)).data;
  const schema = useLibrary().data?.options_schema;
  return useMemo(
    () => (changes && schema ? changeTexts(changes, schema) : null),
    [changes, schema],
  );
}

// The revision of the project. It changes with every piece, so also with the pieces that a setup
// names.
const useVersion = (project: string): string => useProject(project).data?.revision ?? '';

// The sections of a recipe with the data and the model. The runs of a fit share them, and can
// differ in the others.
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
  // The name of the run whose data and model the next runs should have
  since: string;
  // The changes of the data and the model since this run, as short texts
  changed: string[];
}

// The last run of a fit that has a result or is still going, and the changes of the data and the
// model since then; null if there is no such run
export function useSharedChanges(
  project: string,
  setup: string,
  runs: AnyRun[],
): SharedChanges | null {
  const last = runs.findLast((run) => hasResult(run) || isGoing(run));
  const changes = useRecipeChanges(project, setup, last?.id ?? null, useVersion(project)).data;
  const schema = useLibrary().data?.options_schema;
  const since = last && nameInSentence(last);
  return useMemo(() => {
    if (since === undefined) return null;
    const shared = changes?.filter((change) => SHARED.includes(String(change.path[0]))) ?? [];
    return {
      since,
      changed: shared.length > 0 && schema ? changeTexts(shared, schema).short : [],
    };
  }, [since, changes, schema]);
}
