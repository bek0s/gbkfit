// A run of a fit as it runs, as a view of its board: the best chi-square
// (or cost) so far against the models evaluated (see fit/progress).
import { useState } from 'react';
import { meritOf, type Report } from '@/entities/fit/progress';
import { ProfilePlot } from '@/features/board/ProfilePlot';
import { duration, grouped } from '@/shared/lib/format';
import { InPlace } from '@/shared/ui/slots';
import { Empty } from '@/shared/ui/state/Empty';
import { FigureTitle } from '@/shared/ui/view/FigureTitle';

// The best chi-square so far against the models evaluated
export function ProgressView({ reports, isQueued }: { reports: Report[]; isQueued: boolean }) {
  const [hover, setHover] = useState<number | null>(null);
  // (its models: those of the refits of a bootstrap are of other data)
  const points = reports.filter((r) => r.stage !== 'bootstrap' && Number.isFinite(r.best_chi2));
  const merit = meritOf(reports);
  if (points.length < 2)
    return (
      <Empty>
        {isQueued ? 'Waiting for a free place on the server' : 'Evaluating its first models…'}
      </Empty>
    );
  const at = hover === null ? undefined : points[hover];
  return (
    <div className="board-body">
      <figure className="board-figure fit-progress" style={{ height: '100%' }}>
        <FigureTitle title={`Lowest ${merit} so far`} about="against the evaluations" />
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
