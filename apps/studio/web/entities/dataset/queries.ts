// What the server computes for the datasets of a project: the checks of the library, the sampling
// for an observation, and the thumbnails.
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

/** The checks of the datasets of a project, from the headers of their files. */
export const DATASET_CHECKS: CheckedFolder<DatasetCheck> = {
  folder: 'datasets',
  nameOf: ({ dataset }) => dataset,
  ask: (query, signal) => call('get', '/dataset-checks', { query, signal }),
  onScreen: new Set(),
};

/** The description of a dataset, from the headers of its files only. */
export const useDatasetDescription = (dataset: Draft | null) =>
  useDescribed(draftQuery('/descriptions/dataset', dataset));

/** The problems in the values of a dataset. The server reads all values for this. */
export const useDatasetValuesDescription = (dataset: Draft | null) =>
  useDescribed({
    ...draftQuery('/descriptions/dataset-values', dataset),
    placeholderData: undefined,
  });

/**
 * The sampling that a dataset gives an observation. Without a type it is for the type that fits the
 * data.
 */
export const datasetSamplingQuery = (asked: DatasetSamplingRequest | null) => ({
  ...draftQuery('/descriptions/dataset-sampling', asked),
  placeholderData: undefined,
});

export const useDatasetSampling = (asked: DatasetSamplingRequest | null) =>
  useQuery(datasetSamplingQuery(asked));

/** The thumbnail of a dataset. */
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

// The values of maps in files, in their order; undefined until they are read
export function useMapsOfFiles(maps: DataFileSource[]): (Float32Array | undefined)[] {
  const view = { view: 'planes', item: null, kinds: ['data'], channel: 0 } as const;
  return useViews<'planes'>(
    maps.map((map) => ({ viewed: ofData(map), view: { ...view, kinds: ['data'] } })),
    JSON.stringify(maps),
  ).views.map((shown) => shown?.of.data?.values);
}
