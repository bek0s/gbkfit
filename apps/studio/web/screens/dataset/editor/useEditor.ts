import { dataKey, NO_DRAFT, type Draft } from '@/entities/dataset/draft';
import type { Kind } from '@/entities/dataset/kinds';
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
import type { Options } from '@/entities/library/schema';
import { hasError, type Problem } from '@/shared/lib/problems';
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
  // Those of the draft, and of its preview
  problems: Problem[];
  // Whether it waits for a header
  isReading: boolean;
  // What prepares its files; null: it needs nothing, or it has an error
  request: PrepRequest | null;
  // The files prepared to be looked at
  preview: ReturnType<typeof usePreparing> & { status: PreviewStatus; resolved: Resolved | null };
}

// The draft of a dataset that is edited, new or of the project
export function useEditor(project: string, startKind: Kind, startDraft: Draft): Editor {
  const state = useDraftState(startKind, startDraft);
  const resolved = useResolved(state.kind, state.draft);
  useKeptOver(state, resolved);
  const own = useDatasetProblems(project, resolved, { ofValues: true });
  const isWaiting = isReading(resolved);
  const canPrepare = !hasError(own) && !isWaiting && needsPrep(resolved);
  const request = canPrepare ? prepRequest(resolved) : null;

  const preview = usePreparing(project, dataKey(state.draft));
  const { preparation } = preview;
  const made =
    preparation?.state === 'complete' && preparation.is_preview ? preparation.files : null;
  const files = made && made.length > 0 ? made : null;
  const prepared = useResolved(state.kind, files ? draftOfPrepared(resolved, files) : NO_DRAFT);
  const status = (): PreviewStatus => {
    if (preview.running) return 'running';
    if (preview.error) return 'failed';
    if (made === null) return 'none';
    // The server keeps them only for a while
    if (files === null) return 'gone';
    return request && preview.isOf(request) ? 'ready' : 'stale';
  };
  const failures = preview.running ? [] : (preview.error ?? '').split('\n');
  return {
    state,
    resolved,
    options: datasetOptions(resolved, project),
    problems: [
      ...own,
      ...failures
        .filter((line) => line.trim())
        .map((message): Problem => ({ severity: 'error', path: ['prepare'], message })),
    ],
    isReading: isWaiting,
    request,
    preview: { ...preview, status: status(), resolved: files && prepared },
  };
}
