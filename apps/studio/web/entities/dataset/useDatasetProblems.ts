import { hasError, type Problem } from '@/shared/lib/problems';
import { datasetOptions } from './options';
import { draftProblems, isWhole, libraryProblems } from './problems';
import { useDatasetDescription, useDatasetValuesDescription } from './queries';
import type { Resolved } from './resolved';

// The problems of the draft of a dataset. First come the inputs that are missing. When all files
// are described and every item has data, the library checks how the files fit together. With
// `ofValues` it also checks the values, which it has to read, but only if there are no errors. The
// list is empty while the draft is null.
export function useDatasetProblems(
  project: string,
  resolved: Resolved | null,
  { ofValues }: { ofValues: boolean },
): Problem[] {
  const asked =
    resolved && isWhole(resolved) ? { project, content: datasetOptions(resolved, project) } : null;
  const files = useDatasetDescription(asked);
  const own = resolved ? draftProblems(resolved) : [];
  const ofFiles = asked ? files.problems : [];
  const isSound = files.isCurrent && !hasError([...own, ...ofFiles]);
  const values = useDatasetValuesDescription(ofValues && isSound ? asked : null);
  if (resolved === null) return [];
  return [...own, ...libraryProblems(resolved, [...ofFiles, ...values.problems])];
}
