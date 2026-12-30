// The preparations of data files. The server runs one after another, and its events report the
// progress (see shared/api/streamed.ts).
import { useMutation } from '@tanstack/react-query';
import { call } from '@/shared/api/client';
import { newId } from '@/shared/lib/ids';
import type { PrepRequest } from './preparation';

/**
 * Prepare files, for a dataset or for a preview. The files of a preview are deleted after a while.
 */
export const usePrepareFiles = (project: string) =>
  useMutation({
    mutationFn: ({ request, isPreview }: { request: PrepRequest; isPreview: boolean }) =>
      call('post', '/preparations', {
        body: { ...request, request_id: newId(), project, is_preview: isPreview },
      }),
  });

/** Keep the files of a preview. */
export const useKeepPreparation = () =>
  useMutation({
    mutationFn: (id: string) =>
      call('post', '/preparations/{preparation_id}/keep', { path: { preparation_id: id } }),
  });

export const useStopPreparation = () =>
  useMutation({
    mutationFn: (id: string) =>
      call('post', '/preparations/{preparation_id}/stop', { path: { preparation_id: id } }),
  });
