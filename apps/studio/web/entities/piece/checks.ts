// Checks of all pieces of one folder, for a list that shows them. A check depends on the files that
// a piece names, so the server needs time for each. One question asks for all checks. It names the
// pieces on the screen, which the server checks first. The question is repeated until all pieces
// are checked.
import { queryOptions, useQuery, type QueryFunctionContext } from '@tanstack/react-query';
import { useEffect } from 'react';

interface Checks<C> {
  checks: C[];
  nleft: number;
}
type Ask<C> = (
  query: { project: string; first: string[] },
  signal: AbortSignal,
) => Promise<Checks<C>>;

/** A folder whose pieces are checked, and the call that asks the server for the checks. */
export interface CheckedFolder<C> {
  folder: string;
  /** The name of the piece that a check belongs to. */
  nameOf: (check: C) => string;
  ask: Ask<C>;
  /** The names of the pieces that are on the screen now. */
  onScreen: Set<string>;
}

const DRAWN_MS = 50;

/** The key of the checks of a project, for all its folders. */
export const checksKey = (project: string) => ['checks', project] as const;

export const checksQuery = <C>(
  { folder, nameOf, ask, onScreen }: CheckedFolder<C>,
  project: string,
) =>
  queryOptions({
    queryKey: [...checksKey(project), folder],
    queryFn: async ({ client, queryKey, signal }: QueryFunctionContext): Promise<C[]> => {
      // The list must be drawn first, so that its rows can say that they are on the screen
      if (onScreen.size === 0) await new Promise((resolve) => setTimeout(resolve, DRAWN_MS));
      for (;;) {
        const { checks, nleft } = await ask({ project, first: [...onScreen] }, signal);
        if (nleft === 0) return checks;
        // Pieces that are not checked yet keep their previous check
        const names = new Set(checks.map(nameOf));
        client.setQueryData<C[]>(queryKey, (before = []) => [
          ...checks,
          ...before.filter((check) => !names.has(nameOf(check))),
        ]);
      }
    },
  });

/**
 * The check of a piece as it is saved, undefined until it is known, and the error if the checks
 * have failed.
 */
export function useCheck<C>(
  checked: CheckedFolder<C>,
  project: string,
  name: string,
  isOnScreen: boolean,
): { check: C | undefined; error: Error | null } {
  const { onScreen } = checked;
  useEffect(() => {
    if (!isOnScreen) return;
    onScreen.add(name);
    return () => void onScreen.delete(name);
  }, [onScreen, name, isOnScreen]);
  const { data: check, error } = useQuery({
    ...checksQuery(checked, project),
    select: (checks) => checks.find((check) => checked.nameOf(check) === name),
  });
  return { check, error };
}
