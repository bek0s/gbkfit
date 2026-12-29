// What the server makes of the datasets of a project.
import { useMutation, useQuery } from '@tanstack/react-query';
import { ofData, useViews } from '@/entities/evaluation/queries';
import { useProject } from '@/entities/project/queries';
import { call } from '@/shared/api/client';
import type { DataFileSource } from '@/shared/api/contract';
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

// What a dataset of a project gives an observation of a type (none: of
// that of such data), to copy into it (see the server's
// /observations/of-dataset): that type, the options of its sampling, and
// the Gaussian of its beam, if it has one
interface DatasetGivesAsked {
  project: string;
  dataset: string;
  type?: string;
}

export function useDatasetGives() {
  return useMutation({
    mutationFn: ({ project, dataset, type }: DatasetGivesAsked) =>
      call('post', '/observations/of-dataset', { body: { project, dataset, type } }),
  });
}

// The same, as a dataset is (read anew as it is saved, by its time, as its
// project gives it; none: nothing)
export function useGivenByDataset(project: string, dataset: string | null, type: string) {
  const saved = useProject(project).data?.pieceOf('datasets', dataset ?? '')?.modified ?? '';
  return useQuery({
    queryKey: keys.view('dataset-gives', project, dataset ?? '', type, saved),
    enabled: dataset !== null,
    retry: false,
    staleTime: Infinity,
    queryFn: ({ signal }) =>
      call('post', '/observations/of-dataset', {
        signal,
        body: { project, dataset: dataset ?? '', type },
      }),
  });
}

// The values of maps of files, in their order (undefined until read)
export function useMapsOfFiles(maps: DataFileSource[]): (Float32Array | undefined)[] {
  const view = { view: 'planes', item: null, kinds: ['data'], channel: 0 } as const;
  return useViews<'planes'>(
    maps.map((map) => ({ viewed: ofData(map), view: { ...view, kinds: ['data'] } })),
    JSON.stringify(maps),
  ).views.map((shown) => shown?.of.data?.values);
}
