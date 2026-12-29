import { hasError, type Problem } from '@/shared/lib/problems';
import { datasetOptions } from './options';
import { isWhole, libraryProblems, problemsOf } from './problems';
import { useDatasetDescription, useDatasetValuesDescription } from './queries';
import type { Resolved } from './resolved';

// The problems of the draft of a dataset of a project: what the user is still to give; what
// the library finds of its files together, once each is described and every item has its data;
// and what it finds of their values, if asked, which reads them. None of null, a draft not
// known yet.
export function useDatasetProblems(
  project: string,
  resolved: Resolved | null,
  { ofValues }: { ofValues: boolean },
): Problem[] {
  const asked =
    resolved && isWhole(resolved) ? { project, content: datasetOptions(resolved, project) } : null;
  const files = useDatasetDescription(asked);
  const own = resolved ? problemsOf(resolved) : [];
  const ofFiles = asked ? (files.data?.problems ?? []) : [];
  const isSound =
    files.data !== undefined && !files.isPlaceholderData && !hasError([...own, ...ofFiles]);
  const values = useDatasetValuesDescription(ofValues && isSound ? asked : null);
  if (resolved === null) return [];
  return [...own, ...libraryProblems(resolved, [...ofFiles, ...(values.data?.problems ?? [])])];
}
