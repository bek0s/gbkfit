import { useMutation } from '@tanstack/react-query';
import { useEffect, useRef, useState } from 'react';
import { dataKey } from '@/entities/dataset/draft';
import { datasetOptions } from '@/entities/dataset/options';
import { preparedOptions } from '@/entities/dataset/preparation';
import type { Options } from '@/entities/library/schema';
import { call } from '@/shared/api/client';
import type { PreparedFiles } from '@/shared/api/contract';
import type { Problem } from '@/shared/lib/problems';
import type { Editor } from './useEditor';
import { usePreparing } from './usePreparing';

// Writes the dataset of an editor: of its files as they are, of the copies of its preview,
// which are then kept, if that is of the edits as they are, or else of copies that prep
// makes now
export function useCommit(
  project: string,
  { state, resolved, request, preview }: Editor,
  write: (content: Options, isPrepared: boolean) => Promise<void>,
) {
  const keep = useMutation({
    mutationFn: (id: string) => call('post', '/preparations/{id}/keep', { path: { id } }),
  });
  const preparing = usePreparing(project, dataKey(state.draft));
  const [isWriting, setWriting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const finish = async (prepared: readonly PreparedFiles[] | null) => {
    setWriting(true);
    setError(null);
    try {
      await write(
        prepared ? preparedOptions(resolved, prepared, project) : datasetOptions(resolved, project),
        prepared !== null,
      );
    } catch (failure) {
      setError((failure as Error).message);
    } finally {
      setWriting(false);
    }
  };

  // Once for each preparation, as its files are made
  const { preparation } = preparing;
  const finished = useRef<string | null>(null);
  useEffect(() => {
    if (preparation?.state === 'complete' && finished.current !== preparation.id) {
      finished.current = preparation.id;
      void finish(preparation.files);
    }
  });
  const commit = () => {
    setError(null);
    if (request === null) void finish(null);
    else if (preview.status === 'ready' && preview.preparation)
      keep.mutate(preview.preparation.id, { onSuccess: ({ files }) => finish(files) });
    else preparing.prepare(request, false);
  };

  const isPreparing = preparing.running || keep.isPending;
  const failed = error ?? preparing.error ?? keep.error?.message ?? null;
  return {
    commit,
    isBusy: isPreparing || isWriting,
    // What it does now, in words
    phase: isPreparing ? 'Preparing the files…' : isWriting ? 'Saving…' : null,
    // Why it failed, which no field can fix
    problems:
      failed === null ? [] : [{ severity: 'error', path: [], message: failed } satisfies Problem],
  };
}
