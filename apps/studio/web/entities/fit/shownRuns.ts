// Which runs of a fit its row shows (see RunsBar).

// A run: its key, its χ²ᵣ as the row says it (null: none) and as it is,
// and whether it converged
export interface RunFit {
  key: string;
  chi2: string | null;
  value: number | null;
  converged: boolean;
}

// The runs whose fits are compared, of those that have one: those that
// converged, if any did, else all
export function comparedRuns<R extends { converged: boolean }>(fitted: R[]): R[] {
  const good = fitted.filter((run) => run.converged);
  return good.length ? good : fitted;
}

// The runs shown (their keys, newest first), of runs oldest first: the
// newest, up to as many as there is room for, the last of them giving way
// to the one with the lowest χ²ᵣ, if that is older; then that shown on the
// page (current), or shown last of those out of the row (older). And the
// run with the lowest χ²ᵣ of those compared; said so only if the others
// have another.
export function shownRuns(
  runs: RunFit[],
  room: number,
  current: string | null,
  older: string | null,
): { shown: string[]; lowest: string | null; isLowestSaid: boolean } {
  const compared = comparedRuns(runs.filter((run) => run.value !== null));
  const best = compared.reduce<RunFit | null>(
    (least, run) => (least === null || run.value! <= least.value! ? run : least),
    null,
  );
  const isLowestSaid = best !== null && compared.some((run) => run.chi2 !== best.chi2);
  const newest = runs.map((run) => run.key).reverse();
  const shown = newest.slice(0, room);
  if (isLowestSaid && !shown.includes(best.key)) shown[shown.length - 1] = best.key;
  const extra = [current, older].find(
    (key) => key !== null && newest.includes(key) && !shown.includes(key),
  );
  return { shown: extra ? [...shown, extra] : shown, lowest: best?.key ?? null, isLowestSaid };
}
