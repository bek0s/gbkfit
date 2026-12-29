// A run of a fit as it runs: the reports of its progress (its product
// logs/progress.jsonl, read again every few seconds; see the library's
// FitProgress), and as a view of its board, the best chi-square (or cost)
// so far against the models evaluated.
import { useMemo, useState } from 'react';
import { useFileText, type FitReport } from '../../api/queries';
import { duration, grouped } from '../../components/format';
import { PictureName } from '../../components/MapPanel';
import { InPlace } from '../../components/ui/places';
import { ProfilePlot } from '../board/ProfilePlot';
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

// The best chi-square so far against the models evaluated
export function ProgressView({ reports, isQueued }: { reports: Report[]; isQueued: boolean }) {
  const [hover, setHover] = useState<number | null>(null);
  // (its models: those of the refits of a bootstrap are of other data)
  const points = reports.filter((r) => r.stage !== 'bootstrap' && Number.isFinite(r.best_chi2));
  const merit = meritOf(reports);
  if (points.length < 2)
    return (
      <div className="board-empty">
        {isQueued ? 'Waiting for a free place on the server' : 'Evaluating its first models…'}
      </div>
    );
  const at = hover === null ? undefined : points[hover];
  return (
    <div className="board-body">
      <figure className="board-figure fit-progress" style={{ height: '100%' }}>
        <PictureName title={`Lowest ${merit} so far`} about="against the evaluations" />
        <div className="board-plot">
          <ProfilePlot
            x={points.map((r) => r.nevals)}
            unit="evaluations"
            data={null}
            lines={[
              {
                key: 'best',
                name: '',
                colour: 'var(--cat1)',
                values: points.map((r) => r.best_chi2),
              },
            ]}
            isFromZero={false}
            onHover={setHover}
            label={`The lowest ${merit} against the evaluations`}
          />
        </div>
      </figure>
      {at && (
        <InPlace name="readout">{`${grouped(at.nevals)} evaluations · ${duration(at.elapsed)} · lowest ${merit} ${at.best_chi2.toPrecision(7)}`}</InPlace>
      )}
    </div>
  );
}
