import { hasError, type Problem } from '@/shared/lib/problems';
import { datasetOptions } from './options';
import { errorsMadeFrom } from './preparation';
import { pagePath, problemsOf } from './problems';
import { useDatasetDescription, useDatasetValuesDescription } from './queries';
import { isReading, planeToChoose, type Resolved } from './resolved';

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
    resolved && !isReading(resolved) && hasItsData(resolved)
      ? { project, content: datasetOptions(resolved, project) }
      : null;
  const files = useDatasetDescription(asked);
  const own = resolved ? problemsOf(resolved) : [];
  const ofFiles = asked ? (files.data?.problems ?? []) : [];
  const toFix = ofFiles.filter((problem) => !(resolved && willBeMade(resolved, problem)));
  const isSound =
    files.data !== undefined && !files.isPlaceholderData && !hasError([...own, ...toFix]);
  const values = useDatasetValuesDescription(ofValues && isSound ? asked : null);
  if (resolved === null) return [];
  const found = [...toFix, ...(values.data?.problems ?? [])];
  return [...own, ...found.map((each) => ({ ...each, path: pagePath(resolved.kind, each.path) }))];
}

// Whether every item has its data, and the image of them where a file holds several
const hasItsData = ({ slots, draft, arrays }: Resolved) =>
  slots.every(({ key }) => {
    const { data } = draft.items[key].files;
    return data !== undefined && !planeToChoose(data, arrays[key]?.found.data);
  });

// Whether a problem is that there are no errors, which prep is to make
const willBeMade = (resolved: Resolved, { severity, path }: Problem) =>
  errorsMadeFrom(resolved) !== null && severity === 'warning' && path.join('.') === 'error';
