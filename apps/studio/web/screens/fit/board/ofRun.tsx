import type { FitRun } from '@/entities/run/fitRun';
import type { NamedValue } from '@/entities/run/values';
import type { OwnView } from '@/features/board/Board';
import type { CsvCell } from '@/shared/lib/csv';
import type { Options } from '@/shared/lib/options';
import { saveCsv } from '@/shared/lib/save';
import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import type { PictureText } from '@/shared/ui/view/ViewTabs';
import { ProgressView } from '../run/Live';
import { PosteriorView } from '../run/Posterior';
import { RunCurves } from './FitCurves';
import type { FitLook } from './look';
import type { Pictured } from './ObservedBoard';

// A run of a fit, as the board shows it
export interface RunShown {
  run: FitRun;
  // The options of each galaxy at the best fit
  galaxies: Options[];
  // The free parameters
  free: NamedValue[];
  name: string;
  texts: PictureText[];
  // Makes the table of its values
  table: () => CsvCell[][];
}

export const hasBestFit = ({ result, bestFit }: FitRun) => result !== null && bestFit !== null;

// What the board shows of a run: its best fit, or its progress while it runs
export function ofRun(
  shown: RunShown,
  look: FitLook,
  evaluation: Pick<Pictured, 'of' | 'evaluated' | 'observations'>,
): Pictured {
  const { run, name, texts, table } = shown;
  // While a run is read, the board shows what is known of it from the fit
  const isKnown = !run.isReading || evaluation.observations.some(({ type }) => type !== null);
  return {
    ...evaluation,
    model: 'Best fit',
    name,
    own: run.isRunning ? [progressOf(run)] : isKnown ? resultViews(shown, look) : [],
    texts: isKnown ? texts : [],
    exports: hasBestFit(run)
      ? [{ label: 'Values as CSV', onClick: () => saveCsv(table(), `${name}-values`) }]
      : [],
    empty: run.failed ? (
      <Failure>{run.failed}</Failure>
    ) : run.isReading ? (
      'Reading the run…'
    ) : (
      'No result'
    ),
  };
}

const progressOf = ({ progress, entry }: FitRun): OwnView => ({
  value: 'progress',
  label: 'Progress',
  content: <ProgressView reports={progress.points} isQueued={entry.state === 'queued'} />,
});

// The views of the result of a run. They are there while the run is read too, so that the chosen
// view stays when the user goes through the runs.
function resultViews({ run, galaxies, free, name }: RunShown, look: FitLook): OwnView[] {
  if (!hasBestFit(run) && !run.isReading) return [];
  const curves = hasBestFit(run) ? (
    <RunCurves look={look} run={run.entry} galaxies={galaxies} name={name} />
  ) : (
    <Empty>Reading the run…</Empty>
  );
  const views: OwnView[] = [{ value: 'curves', label: 'Curves', content: curves }];
  if ('has_posterior' in run.entry && run.entry.has_posterior)
    views.push({
      value: 'posterior',
      label: 'Posterior',
      content: <PosteriorView run={run.entry} free={free} />,
    });
  return views;
}
