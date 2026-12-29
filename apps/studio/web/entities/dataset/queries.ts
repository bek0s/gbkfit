// What the server makes of the datasets of a project: what they give an observation,
// and their pictures.
import { useQuery } from '@tanstack/react-query';
import { ofData, useViews } from '@/entities/evaluation/queries';
import { useProject } from '@/entities/project/queries';
import { call } from '@/shared/api/client';
import type { DataFileSource, DatasetSamplingRequest } from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';
import { keys } from '@/shared/api/queries';

// A dataset of a project drawn small (see the server's /datasets/picture):
// of a cube, its light summed over its channels; of maps, its velocities
// (centred on their median), if it has them, else its first map; at most
// size pixels across (none: nothing); a dataset by name, drawn anew as
// it is saved (by its time, as its project gives it)
export function useDatasetPicture(
  project: string,
  dataset: string | Record<string, unknown> | null,
  size = 48,
) {
  const saved =
    useProject(project).data?.pieceOf('datasets', typeof dataset === 'string' ? dataset : '')
      ?.modified ?? '';
  return useQuery({
    queryKey: keys.view('dataset-picture', project, JSON.stringify(dataset), size, saved),
    enabled: dataset !== null,
    retry: false,
    staleTime: Infinity,
    queryFn: async ({ signal }) => {
      const picture = await call('post', '/datasets/picture', {
        signal,
        body: { project, dataset: dataset ?? '', size },
      });
      return {
        ...picture,
        values: Float32Array.from(picture.values, (v) => (v === null ? NaN : v)),
      };
    },
  });
}

/** What a dataset gives an observation of a type (none: of that of such data). */
export const datasetSamplingQuery = (asked: DatasetSamplingRequest | null) => ({
  ...draftQuery('/descriptions/dataset-sampling', asked),
  placeholderData: undefined,
});

export const useDatasetSampling = (asked: DatasetSamplingRequest | null) =>
  useQuery(datasetSamplingQuery(asked));

// The values of maps of files, in their order (undefined until read)
export function useMapsOfFiles(maps: DataFileSource[]): (Float32Array | undefined)[] {
  const view = { view: 'planes', item: null, kinds: ['data'], channel: 0 } as const;
  return useViews<'planes'>(
    maps.map((map) => ({ viewed: ofData(map), view: { ...view, kinds: ['data'] } })),
    JSON.stringify(maps),
  ).views.map((shown) => shown?.of.data?.values);
}
