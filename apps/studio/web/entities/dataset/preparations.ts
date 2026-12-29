// The preparations of files of data, which the server makes one after another. How each goes
// is told by its events (see shared/api/streamed.ts).
import { useMutation } from '@tanstack/react-query';
import { call } from '@/shared/api/client';
import { newId } from '@/shared/lib/ids';
import type { PrepRequest } from './preparation';

/** Have files prepared: for a dataset, or to be looked at, which are kept only for a while. */
export const usePrepareFiles = (project: string) =>
  useMutation({
    mutationFn: ({ request, isPreview }: { request: PrepRequest; isPreview: boolean }) =>
      call('post', '/preparations', {
        body: { ...request, request_id: newId(), project, is_preview: isPreview },
      }),
  });

/** Keep the files of a preparation that was to be looked at. */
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
