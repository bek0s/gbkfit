// The cubes that the server makes (e.g. the model of a fit) and keeps while
// they are used, each at a path of its own, which the answer that made it
// gives. A view of one that it has released (e.g. of a page left open) fails
// as gone: the answer is then asked for again, which makes the cube anew at
// another path, and the view of it follows.
import type { QueryClient } from '@tanstack/react-query';
import { ApiError } from './client';

// (ms; a cube gone sooner made room for others of the same page: made again,
// it would take the place of these, and so on)
const LASTING = 60_000;

const isGone = (error: unknown) => error instanceof ApiError && error.info.type === 'gone';

// How a view of a cube is tried again: while the cube is made anew, for
// half a minute, else as often as given
export const triedAgain = (times: number) => (failures: number, error: Error) =>
  failures < (isGone(error) ? 5 : times);

// Ask again for the answers in use whose cubes are gone, as views of these
// fail; returns what stops it
export function renewCubes(client: QueryClient): () => void {
  return client.getQueryCache().subscribe((event) => {
    if (event.type !== 'updated') return;
    const { action, query: view } = event;
    const isFirst =
      action.type === 'error' || (action.type === 'failed' && action.failureCount === 1);
    if (!isFirst || !isGone(action.error)) return;
    void client.invalidateQueries(
      {
        type: 'active',
        predicate: ({ state }) =>
          Date.now() - state.dataUpdatedAt > LASTING &&
          cubesOf(state.data).some((path) => view.queryKey.includes(path)),
      },
      { cancelRefetch: false },
    );
  });
}

// The paths of the cubes that an answer gives (of a galaxy, one; of an
// observation, one of each of its arrays)
function cubesOf(answer: unknown): string[] {
  const { path, arrays } = (answer ?? {}) as { path?: unknown; arrays?: unknown };
  return [
    path,
    ...(Array.isArray(arrays)
      ? arrays.map((array) => (array as { path?: unknown } | null)?.path)
      : []),
  ].filter((each) => typeof each === 'string');
}
