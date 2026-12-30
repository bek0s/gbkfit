import { useEffect, useRef, useState } from 'react';
import type { DatasetDraft } from '@/entities/dataset/draft';
import { datasetOptions } from '@/entities/dataset/options';
import { preparedOptions } from '@/entities/dataset/preparation';
import { useKeepPreparation } from '@/entities/dataset/preparations';
import type { Resolved } from '@/entities/dataset/resolved';
import type { PreparedFiles } from '@/shared/api/contract';
import type { Options } from '@/shared/lib/options';
import type { Problem } from '@/shared/lib/problems';
import { isSame } from '@/shared/lib/same';
import type { Editing } from './editing';
import type { Editor } from './useEditor';
import { usePreparing } from './usePreparing';

// Returns the start of the next edit if the draft was edited during the save; null if it was not
type Later = () => Editing | null;

interface Actions {
  // Writes the dataset. The result is true if the dataset now has the name that the editor shows.
  write: (content: Options, isPrepared: boolean, later: Later) => Promise<boolean>;
  // Called after a write with the result true
  onSaved: (saved: DatasetDraft, later: Later) => void;
}

// The state at the time when Save is pressed. The user can go on editing while the files are
// prepared.
interface Pressed extends Actions {
  resolved: Resolved;
}

// Saves the dataset of an editor. Without edits, the dataset uses the files as they are. With
// edits, it uses the copies of the preview if the preview has the present edits, and the server
// then keeps these copies. Otherwise a preparation writes the copies first.
export function useCommit(
  project: string,
  { state, resolved, request, preview }: Editor,
  actions: Actions,
) {
  const keep = useKeepPreparation();
  // The preparation belongs to the save, so a change of the data in the editor does not drop it
  const preparing = usePreparing(project, null);
  const [isWriting, setWriting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const latest = useRef(state.draft);
  latest.current = state.draft;
  const finish = async (
    { resolved, write, onSaved }: Pressed,
    prepared: readonly PreparedFiles[] | null,
  ) => {
    const saved = resolved.draft;
    const later = () => (isSame(saved, latest.current) ? null : { saved, shown: latest.current });
    setWriting(true);
    try {
      const content = prepared
        ? preparedOptions(resolved, prepared, project)
        : datasetOptions(resolved, project);
      if (await write(content, prepared !== null, later)) onSaved(saved, later);
    } catch (failure) {
      setError((failure as Error).message);
    } finally {
      setWriting(false);
    }
  };

  // The save that waits for the prepared files; null if there is none
  const waiting = useRef<Pressed | null>(null);
  const { preparation } = preparing;
  useEffect(() => {
    if (waiting.current === null || preparation?.state !== 'complete') return;
    const pressed = waiting.current;
    waiting.current = null;
    void finish(pressed, preparation.files);
  });
  const commit = () => {
    const pressed = { ...actions, resolved };
    setError(null);
    keep.reset();
    preparing.forget();
    if (request === null) void finish(pressed, null);
    else if (preview.status === 'ready' && preview.preparation)
      keep.mutate(preview.preparation.id, { onSuccess: ({ files }) => finish(pressed, files) });
    else {
      // Save tries again after a failed preview, so the failure is cleared
      if (preview.status === 'failed') preview.forget();
      waiting.current = pressed;
      preparing.prepare(request, false);
    }
  };

  const isPreparing = preparing.running || keep.isPending;
  const failed = error ?? preparing.failed?.why ?? keep.error?.message ?? null;
  return {
    commit,
    isBusy: isPreparing || isWriting,
    // The present step of the save, as text; null if there is no save
    phase: isPreparing ? 'Preparing the files…' : isWriting ? 'Saving…' : null,
    // The reason why the last save failed. It has no path, because no field can fix it. The user
    // can only try again.
    problems:
      failed === null ? [] : [{ severity: 'error', path: [], message: failed } satisfies Problem],
  };
}
