// The curves of models along the radius of a galaxy, as a view of a board
// (see Board): a plot of each kind (e.g. the rotation), one under the
// other, with the bands of the errors of a fit; Export saves them as a
// table. Of the curves, those that change with the radius: a value alone
// is among the parameters.
import type { ReactNode } from 'react';
import { saveCsv } from '@/shared/lib/save';
import { CurvePlot } from '@/shared/plot/CurvePlot';
import { curvesTable, type Curve } from '@/shared/plot/curves';
import { Empty } from '@/shared/ui/state/Empty';
import { Figure } from '@/shared/ui/view/Figure';
import styles from './CurvesView.module.css';
import { Alerts } from '../Alerts';
import { BoardBar } from '../BoardBar';
import { BoardBody } from '../BoardBody';
import { GAP } from '../layout';

// The least height of a plot with its name (px)
const LEAST = 210;

// The curves of a kind: its title, their unit, and whether they are drawn
// on a logarithmic axis
export interface CurvePlotted {
  title: string;
  unit: string;
  log: boolean;
  curves: Curve[];
}

// Whether a curve changes with the radius
export function changes({ values }: Curve): boolean {
  const known = values.filter((v): v is number => v !== null && Number.isFinite(v));
  return (
    known.length > 1 &&
    Math.max(...known) - Math.min(...known) > 1e-6 * Math.max(...known.map(Math.abs))
  );
}

export function CurvesView({
  plots,
  radius,
  name,
  alerts = [],
  isStale = false,
  empty,
  children,
}: {
  plots: CurvePlotted[];
  // The radii of the curves (arcsec), but of those with their own
  radius: (number | null)[];
  // What the table is saved as
  name: string;
  // What is wrong with some of them
  alerts?: string[];
  // Whether they are seen to be of before, e.g. of an error, which is among the alerts
  isStale?: boolean;
  // What shows without any (e.g. what failed, or a wait)
  empty: ReactNode;
  // The tools of the view (e.g. what the curves are of)
  children?: ReactNode;
}) {
  const shown = plots.filter(({ curves }) => curves.length > 0);
  const asTable = () => saveCsv(curvesTable(shown, radius), name);
  return (
    <>
      <BoardBar
        ofObservation={false}
        exports={shown.length ? [{ label: 'Curves as CSV', onClick: asTable }] : []}
      >
        {children}
      </BoardBar>
      <Alerts lines={alerts} />
      {shown.length === 0 ? (
        <Empty>{empty}</Empty>
      ) : (
        <BoardBody rolls>
          {(room) => {
            const height = Math.max(
              LEAST,
              Math.floor((room.height - (shown.length - 1) * GAP) / Math.max(2, shown.length)),
            );
            return shown.map(({ title, unit, log, curves }) => (
              <Figure
                key={title}
                title={title}
                about={[
                  ...(curves.some(({ band }) => band) ? ['±1σ'] : []),
                  ...(log ? ['logarithmic'] : []),
                ].join(', ')}
                height={height}
              >
                <div className={styles.curves} data-stale={isStale || undefined}>
                  <CurvePlot curves={curves} radius={radius} unit={unit} isLog={log} empty="" />
                </div>
              </Figure>
            ));
          }}
        </BoardBody>
      )}
    </>
  );
}
