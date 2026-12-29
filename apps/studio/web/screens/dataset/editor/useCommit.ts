import { useMutation } from '@tanstack/react-query';
import { useEffect, useRef, useState } from 'react';
import type { Draft } from '@/entities/dataset/draft';
import { datasetOptions } from '@/entities/dataset/options';
import { preparedOptions } from '@/entities/dataset/preparation';
import type { Resolved } from '@/entities/dataset/resolved';
import type { Options } from '@/entities/library/schema';
import { call } from '@/shared/api/client';
import type { PreparedFiles } from '@/shared/api/contract';
import type { Problem } from '@/shared/lib/problems';
import type { Editor } from './useEditor';
import { usePreparing } from './usePreparing';

interface Actions {
  // Writes the dataset; whether the project has it now under the name of the editor
  write: (content: Options, isPrepared: boolean) => Promise<boolean>;
  // Once it does: what was saved, and what the editor shows by then, which is another if it was
  // edited meanwhile
  onSaved: (saved: Draft, shown: Draft) => void;
}

// A save, all of it as it is when Save is pressed: its files can take a while to be made
interface Pressed extends Actions {
  resolved: Resolved;
}

// Saves the dataset of an editor: of its files as they are, of the copies of its preview,
// which are then kept, if that is of the edits as they are, or else of copies that prep
// makes now
export function useCommit(
  project: string,
  { state, resolved, request, preview }: Editor,
  actions: Actions,
) {
  const keep = useMutation({
    mutationFn: (id: string) =>
      call('post', '/preparations/{preparation_id}/keep', { path: { preparation_id: id } }),
  });
  // Of the data of the save, whatever they are now
  const preparing = usePreparing(project, null);
  const [isWriting, setWriting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const shown = useRef(state.draft);
  shown.current = state.draft;
  const finish = async (
    { resolved, write, onSaved }: Pressed,
    prepared: readonly PreparedFiles[] | null,
  ) => {
    setWriting(true);
    try {
      const content = prepared
        ? preparedOptions(resolved, prepared, project)
        : datasetOptions(resolved, project);
      if (await write(content, prepared !== null)) onSaved(resolved.draft, shown.current);
    } catch (failure) {
      setError((failure as Error).message);
    } finally {
      setWriting(false);
    }
  };

  // The save that waits for its files (null: none does)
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
      waiting.current = pressed;
      preparing.prepare(request, false);
    }
  };

  const isPreparing = preparing.running || keep.isPending;
  const failed = error ?? preparing.error ?? keep.error?.message ?? null;
  return {
    commit,
    isBusy: isPreparing || isWriting,
    // What it does now, in words
    phase: isPreparing ? 'Preparing the files…' : isWriting ? 'Saving…' : null,
    // Why the last save failed, which no field can fix, but another try can
    problems:
      failed === null ? [] : [{ severity: 'error', path: [], message: failed } satisfies Problem],
  };
}
