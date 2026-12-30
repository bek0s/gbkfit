// What a list of the pieces (or the setups) of a project says of each that takes the server a
// while to find, of the files that it names. One question asks it of all of them, those on the
// screen first, and is asked again until none is left.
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

/** The pieces of a folder that a list shows, and how the server is asked for their checks. */
export interface CheckedFolder<C> {
  folder: string;
  /** The name of the piece that a check is of. */
  nameOf: (check: C) => string;
  ask: Ask<C>;
  /** The names of those on the screen. */
  onScreen: Set<string>;
}

const DRAWN_MS = 50;

/** Of the checks of a project, of each folder. */
export const checksKey = (project: string) => ['checks', project] as const;

export const checksQuery = <C>(
  { folder, nameOf, ask, onScreen }: CheckedFolder<C>,
  project: string,
) =>
  queryOptions({
    queryKey: [...checksKey(project), folder],
    queryFn: async ({ client, queryKey, signal }: QueryFunctionContext): Promise<C[]> => {
      // The rows on the screen are known once the list is drawn
      if (onScreen.size === 0) await new Promise((resolve) => setTimeout(resolve, DRAWN_MS));
      for (;;) {
        const { checks, nleft } = await ask({ project, first: [...onScreen] }, signal);
        if (nleft === 0) return checks;
        // Those left are as they were until they are checked
        const names = new Set(checks.map(nameOf));
        client.setQueryData<C[]>(queryKey, (before = []) => [
          ...checks,
          ...before.filter((check) => !names.has(nameOf(check))),
        ]);
      }
    },
  });

/** What was found of a piece, as it is saved (undefined: not known yet), or why nothing was. */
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
