// The models that the server evaluates (see its rendering/evaluations.py), and the views of these
// models, of data files and of datasets. The server keeps the cubes that are being looked at, so a
// view of a cube is ready at once.
//
// The cache keeps a model under its subject, i.e. under the options and values that it is made of.
// The server gives each model a revision, which changes with the subject and with the files that
// the server has read. The cache keeps the views under this revision. So the pictures of a model
// stay as long as the model is the same, and are never mixed with those of another model.
import {
  hashKey,
  keepPreviousData,
  queryOptions,
  skipToken,
  useMutation,
  useQueries,
  useQuery,
  type QueryClient,
} from '@tanstack/react-query';
import { useRef } from 'react';
import { call } from '@/shared/api/client';
import { useLiveQuery } from '@/shared/api/live';
import type {
  DataFileSource,
  DatasetSource,
  Evaluation,
  EvaluationRequest,
  ViewsRequest,
} from '@/shared/api/contract';
import { viewOf, type RequestOf, type ViewData, type ViewName, type ViewRequest } from './views';

export type Subject = EvaluationRequest['of'];
type Source = ViewsRequest['of'];

/** Something that has views: an evaluated model, or data. For data the revision is not known. */
export interface Viewed {
  of: Source;
  revision: string | null;
}

export const ofData = (of: DataFileSource | DatasetSource): Viewed => ({ of, revision: null });

export type Evaluated = Evaluation & { of: Subject };

/**
 * How long an evaluated model is kept after the last screen has stopped showing it (ms). The time
 * is short because the files of the model can change.
 */
const KEPT_MS = 10_000;

/** A key for a subject that stays the same while its options and values are edited. */
const nameOf = (of: Source) => {
  const named = Object.entries(of).filter(([key, value]) => key !== 'title' && isName(value));
  return hashKey([Object.fromEntries(named)]);
};

/** Whether a part of a subject names it, as opposed to its options and its values. */
const isName = (value: unknown) => typeof value !== 'object' || value === null;

/** Whether two subjects are the same model, e.g. a setup before and after an edit. */
export const isSameSubject = (a: Subject, b: Subject) => nameOf(a) === nameOf(b);

const evaluationKey = (of: Subject | null) => ['evaluation', of] as const;
const viewKey = (viewed: Viewed | null, view: ViewRequest) =>
  ['view-of', viewed?.of, viewed?.revision, view] as const;

/**
 * The subject of a model from its key in the cache; null for any other key. The views of a model
 * have other keys, with its revision, so they need not be found here.
 */
export const evaluatedBy = (queryKey: readonly unknown[]): Subject | null =>
  queryKey[0] === 'evaluation' ? (queryKey as ReturnType<typeof evaluationKey>)[1] : null;

/** Whether a key of the cache belongs to a view of data files, which has no revision. */
export const isViewOfFiles = (queryKey: readonly unknown[]): boolean =>
  queryKey[0] === 'view-of' && queryKey[2] === null;

/**
 * An evaluated model; nothing if the subject is null. The screen may be showing views of the model
 * before this one. The same views of the new model are asked for in the same call.
 */
export const evaluationQuery = (of: Subject | null) =>
  queryOptions({
    queryKey: evaluationKey(of),
    queryFn:
      of === null
        ? skipToken
        : async ({ client, signal }): Promise<Evaluated> => {
            // If the model is asked for again without a change, its views are already in the cache
            const isKnown = client.getQueryData(evaluationKey(of)) !== undefined;
            const views = isKnown ? [] : viewsShownOf(client, of);
            const { header, arrays } = await call('post', '/evaluations', {
              body: { of, views },
              signal,
            });
            const evaluated = { ...header, of };
            await Promise.all(
              views.map((view, i) =>
                client.prefetchQuery({
                  ...viewQuery(evaluated, view),
                  queryFn: () => viewOf(view.view, header.views[i], arrays),
                }),
              ),
            );
            forgetViewsBefore(client, evaluated);
            return evaluated;
          },
    placeholderData: keepPreviousData,
    retry: false,
    gcTime: KEPT_MS,
  });

const viewsShownOf = (client: QueryClient, of: Subject): ViewRequest[] =>
  client
    .getQueryCache()
    .findAll({ queryKey: ['view-of'], type: 'active' })
    .map(({ queryKey }) => queryKey as unknown as ReturnType<typeof viewKey>)
    .filter(([, shown]) => shown !== undefined && nameOf(shown) === nameOf(of))
    .map(([, , , view]) => view)
    // A view that uses the mask of another model depends on how that model was then
    .filter((view) => !('mask_of' in view && view.mask_of));

/** Drop the views of earlier revisions of a model that no screen shows any more. */
const forgetViewsBefore = (client: QueryClient, { of, revision }: Evaluated) =>
  client.removeQueries({
    queryKey: ['view-of'],
    type: 'inactive',
    predicate: ({ queryKey }) => {
      const [, shown, before] = queryKey as unknown as ReturnType<typeof viewKey>;
      return shown !== undefined && before !== revision && nameOf(shown) === nameOf(of);
    },
  });

/** A view of an evaluated model or of data; nothing if `viewed` is null. */
export const viewQuery = <Name extends ViewName>(viewed: Viewed | null, view: RequestOf<Name>) =>
  queryOptions({
    queryKey: viewKey(viewed, view),
    queryFn:
      viewed === null
        ? skipToken
        : async ({ client, signal }): Promise<ViewData<Name>> => {
            const { of, revision } = viewed;
            const { header, arrays } = await call('post', '/views', {
              body: { of, views: [view] },
              signal,
            });
            // A file of the model has changed since the model was evaluated
            if (revision !== null && header.revision !== revision)
              void client.invalidateQueries({ queryKey: ['evaluation', of] });
            return viewOf(view.view, header.views[0], arrays);
          },
    placeholderData: keepPreviousData,
    structuralSharing: false,
    retry: false,
  });

export const useEvaluation = (of: Subject | null) =>
  useLiveQuery(evaluationQuery(of), of ? nameOf(of) : undefined);

export const useView = <Name extends ViewName>(viewed: Viewed | null, view: RequestOf<Name>) =>
  useQuery(viewQuery<Name>(viewed, view));

/**
 * Several views side by side, in the given order, and the error if one has failed. A view is
 * undefined until it is read. When the views change, the old ones stay until all new ones are
 * there, so that the whole picture changes at once. `of` names the subject, and when it changes the
 * old views do not stay.
 */
export function useViews<Name extends ViewName>(
  asked: { viewed: Viewed; view: RequestOf<Name> }[],
  of: string,
): { views: (ViewData<Name> | undefined)[]; error: Error | null } {
  const last = useRef<{ of: string; views: (ViewData<Name> | undefined)[] } | null>(null);
  const results = useQueries({
    queries: asked.map(({ viewed, view }) => ({
      ...viewQuery<Name>(viewed, view),
      placeholderData: undefined,
    })),
  });
  const views = results.map(({ data }) => data);
  if (!results.some(({ isLoading }) => isLoading)) last.current = { of, views };
  const isKept = last.current?.of === of && last.current.views.length === views.length;
  return {
    views: isKept ? last.current!.views : views,
    error: results.find(({ error }) => error)?.error ?? null,
  };
}

/** An item of a model, as its observation records it, as a FITS file. */
export const modelFile = (of: Subject, item: string): Promise<Blob> =>
  call('post', '/evaluations/fits', { body: { of, item, kind: 'model' } });

/** Stop a render of the server that takes long (see rendersQuery). */
export const useStopRender = () =>
  useMutation({
    mutationFn: (id: string) =>
      call('post', '/renders/{render_id}/stop', { path: { render_id: id } }),
  });
