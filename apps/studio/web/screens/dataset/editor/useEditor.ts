import { dataKey, NO_DRAFT, type DatasetDraft } from '@/entities/dataset/draft';
import type { DatasetKind } from '@/entities/dataset/kinds';
import { datasetOptions } from '@/entities/dataset/options';
import {
  draftOfPrepared,
  needsPrep,
  prepRequest,
  type PrepRequest,
} from '@/entities/dataset/preparation';
import { isReading, type Resolved } from '@/entities/dataset/resolved';
import { useDatasetProblems } from '@/entities/dataset/useDatasetProblems';
import { useResolved } from '@/entities/dataset/useResolved';
import type { Options } from '@/shared/lib/options';
import { hasError, type Problem } from '@/shared/lib/problems';
import { isSame } from '@/shared/lib/same';
import { useDraftState, type DraftState } from './useDraftState';
import { useKeptOver } from './useKeptOver';
import { usePreparing } from './usePreparing';

export type PreviewStatus = 'none' | 'running' | 'ready' | 'stale' | 'failed' | 'gone';

export interface Editor {
  state: DraftState;
  // The draft with the arrays of its files
  resolved: Resolved;
  // Its options as a dataset
  options: Options;
  // Those of the draft
  problems: Problem[];
  // Whether it waits for a header
  isReading: boolean;
  // What prepares its files; null: it needs nothing, or it has an error
  request: PrepRequest | null;
  // The files prepared to be looked at, and why those of the draft as it is could not be, which
  // Save may still do
  preview: ReturnType<typeof usePreparing> & {
    status: PreviewStatus;
    resolved: Resolved | null;
    problems: Problem[];
  };
}

// The draft of a dataset that is edited, new or of the project
export function useEditor(
  project: string,
  startKind: DatasetKind,
  startDraft: DatasetDraft,
): Editor {
  const state = useDraftState(startKind, startDraft);
  const resolved = useResolved(state.kind, state.draft);
  useKeptOver(state, resolved);
  const problems = useDatasetProblems(project, resolved, { ofValues: true });
  const isWaiting = isReading(resolved);
  const canPrepare = !hasError(problems) && !isWaiting && needsPrep(resolved);
  const request = canPrepare ? prepRequest(resolved) : null;

  const preview = usePreparing(project, dataKey(state.draft));
  const { preparation } = preview;
  const made =
    preparation?.state === 'complete' && preparation.is_preview ? preparation.files : null;
  const files = made && made.length > 0 ? made : null;
  const prepared = useResolved(state.kind, files ? draftOfPrepared(resolved, files) : NO_DRAFT);
  const { failed } = preview;
  const isFailed = !preview.running && failed !== null && isSame(failed.request, request);
  const status = (): PreviewStatus => {
    if (preview.running) return 'running';
    if (isFailed) return 'failed';
    if (made === null) return 'none';
    // The server keeps them only for a while
    if (files === null) return 'gone';
    return request && preview.isOf(request) ? 'ready' : 'stale';
  };
  const failures = isFailed ? failed.why.split('\n') : [];
  return {
    state,
    resolved,
    options: datasetOptions(resolved, project),
    problems,
    isReading: isWaiting,
    request,
    preview: {
      ...preview,
      status: status(),
      resolved: files && prepared,
      problems: failures
        .filter((line) => line.trim())
        .map((message): Problem => ({ severity: 'error', path: ['prepare'], message })),
    },
  };
}
