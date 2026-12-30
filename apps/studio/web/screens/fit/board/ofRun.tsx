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

// A run of a fit
export interface RunShown {
  run: FitRun;
  // The options of those of its best fit
  galaxies: Options[];
  // What it fitted
  free: NamedValue[];
  name: string;
  texts: PictureText[];
  // Its table of values
  table: () => CsvCell[][];
}

export const hasBestFit = ({ result, bestFit }: FitRun) => result !== null && bestFit !== null;

// Its best fit, or as it runs, its progress
export function ofRun(
  shown: RunShown,
  look: FitLook,
  evaluation: Pick<Pictured, 'of' | 'evaluated' | 'observations'>,
): Pictured {
  const { run, name, texts, table } = shown;
  // While it is read, it shows what the fit says of it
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

// The views of its result, which are there while it is read, so that they stay as the runs of a
// fit are looked through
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
