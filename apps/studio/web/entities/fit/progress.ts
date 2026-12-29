// The reports of the progress of a run of a fit (its product
// logs/progress.jsonl, read again every few seconds while it runs; see the
// library's FitProgress), and how far it is in words.
import { useMemo } from 'react';
import { useFileText, type FitReport } from '@/shared/api/queries';
import { duration, grouped } from '@/shared/lib/format';
import { timeLeft } from './time';

export interface Report extends FitReport {
  best_chi2: number;
  best: Record<string, number> | null;
}

const DOING: Record<string, string> = {
  fit: 'fitting',
  uncertainty: 'the errors',
  bootstrap: 'the bootstrap',
};

// The reports of the progress of a run (its product at a path; none yet:
// null), asked again every so often while it runs
export function useReports(path: string | null, every: number | false, version: string): Report[] {
  const text = useFileText(path, every, version);
  return useMemo(
    () =>
      (text.data ?? '')
        .split('\n')
        .filter((line) => line.trim())
        .flatMap((line) => {
          try {
            return [JSON.parse(line) as Report];
          } catch {
            return [];
          }
        }),
    [text.data],
  );
}

// What a run is doing, and how far it is, in a few words each: its stage,
// the models evaluated and the time so far, and the time left, of a length
// known
export function progressText(
  reports: Report[],
): { doing: string; models: string; left: string | null } | null {
  const last = reports.at(-1);
  if (!last) return null;
  const left = timeLeft(reports);
  const far =
    last.total !== null && last.done !== null
      ? `, ${grouped(last.done)} of ${grouped(last.total)} ${last.unit}`
      : '';
  return {
    doing: `${DOING[last.stage] ?? last.stage}${far}`,
    models: `${grouped(last.nevals)} evaluations, ${duration(last.elapsed)}`,
    left: left === null ? null : `about ${duration(left)} left`,
  };
}

export function meritOf(reports: Report[]): string {
  return reports.at(-1)?.merit === 'chi2' ? 'χ²' : 'cost';
}
