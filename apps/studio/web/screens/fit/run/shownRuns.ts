// Which runs of a fit are in its bar (see RunsBar)

// A run with its reduced χ². `chi2` is its text in the bar, `value` the number. Both are null if
// the run has none. `isCompared` says whether the run can be compared with the latest (see
// meritsOf).
export interface RunFit {
  key: string;
  chi2: string | null;
  value: number | null;
  isCompared: boolean;
}

// The keys of the runs in the bar. `runs` are oldest first, the result is newest first.
//
// The bar has the newest runs, as many as `room`. If the run with the lowest χ²ᵣ is older than
// these, it takes the place of the last. If `current`, the run on the page, is not among them, it
// comes at the end. Otherwise `older` does, the last run on the page that the bar left out.
//
// `lowest` is the run with the lowest χ²ᵣ of those that are compared. `isLowestSaid` is false if
// they all have the same χ²ᵣ in the bar.
export function shownRuns(
  runs: RunFit[],
  room: number,
  current: string | null,
  older: string | null,
): { shown: string[]; lowest: string | null; isLowestSaid: boolean } {
  const compared = runs.filter((run) => run.isCompared && run.value !== null);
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
