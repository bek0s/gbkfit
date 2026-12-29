// What the server makes of the datasets of a project: what the library says of them,
// what they give an observation, and their pictures.
import { useQuery } from '@tanstack/react-query';
import { ofData, useViews } from '@/entities/evaluation/queries';
import type { CheckedFolder } from '@/entities/piece/checks';
import { useDescribed } from '@/entities/piece/described';
import { arrayIn, call, type Frame } from '@/shared/api/client';
import type {
  DataFileSource,
  DatasetCheck,
  DatasetSamplingRequest,
  Draft,
  Thumbnail,
  ThumbnailRequest,
} from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';

/** What the datasets of a project are, by the headers of their files. */
export const DATASET_CHECKS: CheckedFolder<DatasetCheck> = {
  folder: 'datasets',
  nameOf: ({ dataset }) => dataset,
  ask: (query, signal) => call('get', '/dataset-checks', { query, signal }),
  onScreen: new Set(),
};

/** How the files of a dataset fit together, from their headers alone. */
export const useDatasetDescription = (dataset: Draft | null) =>
  useDescribed(draftQuery('/descriptions/dataset', dataset));

/** The problems of the values of a dataset, which are read. */
export const useDatasetValuesDescription = (dataset: Draft | null) =>
  useDescribed({
    ...draftQuery('/descriptions/dataset-values', dataset),
    placeholderData: undefined,
  });

/** What a dataset gives an observation of a type (none: of that of such data). */
export const datasetSamplingQuery = (asked: DatasetSamplingRequest | null) => ({
  ...draftQuery('/descriptions/dataset-sampling', asked),
  placeholderData: undefined,
});

export const useDatasetSampling = (asked: DatasetSamplingRequest | null) =>
  useQuery(datasetSamplingQuery(asked));

/** A dataset drawn small. */
interface DatasetPicture extends Thumbnail {
  values: Float32Array;
  shape: number[];
}

export const useDatasetPicture = (asked: ThumbnailRequest | null) =>
  useQuery({
    ...draftQuery('/renders/dataset-thumbnail', asked),
    placeholderData: undefined,
    select: pictureOf,
  });

const pictureOf = (drawn: Frame<Thumbnail>): DatasetPicture => ({
  ...drawn.header,
  ...arrayIn(drawn, 'values'),
});

// The values of maps of files, in their order (undefined until read)
export function useMapsOfFiles(maps: DataFileSource[]): (Float32Array | undefined)[] {
  const view = { view: 'planes', item: null, kinds: ['data'], channel: 0 } as const;
  return useViews<'planes'>(
    maps.map((map) => ({ viewed: ofData(map), view: { ...view, kinds: ['data'] } })),
    JSON.stringify(maps),
  ).views.map((shown) => shown?.of.data?.values);
}
