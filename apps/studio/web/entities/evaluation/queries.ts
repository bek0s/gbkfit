// The models that the server evaluates (see its rendering/evaluations.py), and
// the views of them, of the files of data and of the datasets. The server
// keeps the cubes of what is looked at: a view of them is cut at once.
//
// A model is asked for by what it is of, and evaluated anew once that changes.
// Its views are by its revision, a word that the server makes of what it is of
// and of the files that it read: so the pictures of a model stay as long as it
// is the same, and are never of another.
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
import { viewOf, type RequestOf, type View, type ViewName, type ViewRequest } from './views';

export type Subject = EvaluationRequest['of'];
type Source = ViewsRequest['of'];

/** What views can be asked of: a model evaluated, or data, of no revision known. */
export interface Viewed {
  of: Source;
  revision: string | null;
}

export const ofData = (of: DataFileSource | DatasetSource): Viewed => ({ of, revision: null });

export type Evaluated = Evaluation & { of: Subject };

/**
 * How long a model that no screen shows any more is kept (ms): the files that it
 * was made of can change. Its views are of these files as they were.
 */
const KEPT_MS = 10_000;

/** A word for what a model is of, whatever its options and values are now. */
const nameOf = (of: Source) => {
  const named = Object.entries(of).filter(([key, value]) => key !== 'title' && isName(value));
  return hashKey([Object.fromEntries(named)]);
};

/** Whether a part of what a model is of names it, and is not its options or values. */
const isName = (value: unknown) => typeof value !== 'object' || value === null;

/** Whether two are of the same model, e.g. of a setup before an edit of it and after. */
export const isSameSubject = (a: Subject, b: Subject) => nameOf(a) === nameOf(b);

const evaluationKey = (of: Subject | null) => ['evaluation', of] as const;
const viewKey = (viewed: Viewed | null, view: ViewRequest) =>
  ['view-of', viewed?.of, viewed?.revision, view] as const;

/**
 * A model evaluated (null: none). It comes with the views that are on the
 * screen of the one before it, so that these take no call of their own.
 */
export const evaluationQuery = (of: Subject | null) =>
  queryOptions({
    queryKey: evaluationKey(of),
    queryFn:
      of === null
        ? skipToken
        : async ({ client, signal }): Promise<Evaluated> => {
            // Of one that is asked for again, they are there, if it is the same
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
    // One in the mask of another model is of that as it was
    .filter((view) => !('mask_of' in view && view.mask_of));

/** The views that nothing shows any more of a model as it was before. */
const forgetViewsBefore = (client: QueryClient, { of, revision }: Evaluated) =>
  client.removeQueries({
    queryKey: ['view-of'],
    type: 'inactive',
    predicate: ({ queryKey }) => {
      const [, shown, before] = queryKey as unknown as ReturnType<typeof viewKey>;
      return shown !== undefined && before !== revision && nameOf(shown) === nameOf(of);
    },
  });

/** A view of a model evaluated, or of data (null: none). */
export const viewQuery = <Name extends ViewName>(viewed: Viewed | null, view: RequestOf<Name>) =>
  queryOptions({
    queryKey: viewKey(viewed, view),
    queryFn:
      viewed === null
        ? skipToken
        : async ({ client, signal }): Promise<View<Name>> => {
            const { of, revision } = viewed;
            const { header, arrays } = await call('post', '/views', {
              body: { of, views: [view] },
              signal,
            });
            // A file that the model was made of has changed since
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
 * Views side by side, in their order (undefined: not read yet), and what failed
 * of them. Those before stay until all of the next are there, so that a picture
 * of several changes at once, but not those of something else (of: what they
 * are of).
 */
export function useViews<Name extends ViewName>(
  asked: { viewed: Viewed; view: RequestOf<Name> }[],
  of: string,
): { views: (View<Name> | undefined)[]; error: Error | null } {
  const last = useRef<{ of: string; views: (View<Name> | undefined)[] } | null>(null);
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

/** An item of a model as its observation records it, a FITS file. */
export const modelFile = (of: Subject, item: string): Promise<Blob> =>
  call('post', '/evaluations/fits', { body: { of, item, kind: 'model' } });

/** Give up what the server works out of a model, if it runs long (see rendersQuery). */
export const useStopRender = () =>
  useMutation({
    mutationFn: (id: string) =>
      call('post', '/renders/{render_id}/stop', { path: { render_id: id } }),
  });

/**
 * A piece of a folder of a project has changed, or its files of data ('data'): the models
 * that may name it are evaluated anew. Those that no screen shows are forgotten, so that
 * none shows its old values first.
 */
export function renewEvaluations(client: QueryClient, project: string, folder: string): void {
  const renewed = {
    queryKey: ['evaluation'],
    predicate: ({ queryKey }: { queryKey: readonly unknown[] }) => {
      const [, of] = queryKey as ReturnType<typeof evaluationKey>;
      return of !== null && mayName(of, project, folder);
    },
  };
  client.removeQueries({ ...renewed, type: 'inactive' });
  void client.invalidateQueries(renewed);
}

/** Files of data have changed: the views of them are cut anew. */
export function renewViewsOfData(client: QueryClient): void {
  void client.invalidateQueries({
    queryKey: ['view-of'],
    predicate: ({ queryKey }) => (queryKey as unknown as ReturnType<typeof viewKey>)[2] === null,
  });
}

/**
 * Whether a key is that of a run evaluated. Those of its views are not: they are
 * by its revision, which is another once its files are.
 */
export function isOfRun(queryKey: readonly unknown[], runId: string): boolean {
  const [kind, of] = queryKey as ReturnType<typeof evaluationKey>;
  return kind === 'evaluation' && of?.kind === 'run' && of.run_id === runId;
}

// (a run has all that it is of, and a galaxy of the page its own options)
function mayName(of: Subject, project: string, folder: string): boolean {
  if (of.kind === 'run' || of.project !== project) return false;
  if (folder === 'setups' || folder === 'comparisons') return false;
  return of.kind === 'setup' || (folder !== 'galaxies' && folder !== 'params');
}
