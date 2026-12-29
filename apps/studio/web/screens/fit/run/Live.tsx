// A run of a fit as it runs, as a view of its board: the best chi-square
// (or cost) so far against the models evaluated.
import { useState } from 'react';
import { meritOf } from '@/entities/run/progress';
import { BoardBody } from '@/features/board/BoardBody';
import { ProfilePlot } from '@/shared/plot/ProfilePlot';
import type { ProgressPoint } from '@/shared/api/contract';
import { duration, grouped } from '@/shared/lib/format';
import { InPlace } from '@/shared/ui/slots';
import { Empty } from '@/shared/ui/state/Empty';
import { Figure, FigureBody } from '@/shared/ui/view/Figure';
import styles from './Live.module.css';

// The best chi-square so far against the models evaluated
export function ProgressView({
  reports,
  isQueued,
}: {
  reports: ProgressPoint[];
  isQueued: boolean;
}) {
  const [hover, setHover] = useState<number | null>(null);
  // (its models: those of the refits of a bootstrap are of other data)
  const points = reports.filter((r) => r.stage !== 'bootstrap' && r.best_chi2 !== null);
  const merit = meritOf(reports);
  if (points.length < 2)
    return (
      <Empty>
        {isQueued ? 'Waiting for a free place on the server' : 'Evaluating its first models…'}
      </Empty>
    );
  const at = hover === null ? undefined : points[hover];
  return (
    <>
      <BoardBody>
        {({ height }) => (
          <div className={styles.progress}>
            <Figure
              title={`Lowest ${merit} so far`}
              about="against the evaluations"
              height={height}
            >
              <FigureBody>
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
              </FigureBody>
            </Figure>
          </div>
        )}
      </BoardBody>
      {at && (
        <InPlace name="readout">{`${grouped(at.nevals)} evaluations · ${duration(at.elapsed)} · lowest ${merit} ${at.best_chi2!.toPrecision(7)}`}</InPlace>
      )}
    </>
  );
}
