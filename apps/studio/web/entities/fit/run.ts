// A run of a fit as its page shows it: what is read of it, which can still be on
// its way, or why it cannot be read.
import type { Options } from '@/entities/library/schema';
import { stoppedText } from '@/entities/run/progress';
import { useRunDetail, useRunProgress } from '@/entities/run/queries';
import { isGoing, signOf, type Signed } from '@/entities/run/states';
import type {
  AnyRun,
  FitResult,
  FittedElement,
  FittedObservation,
  ProgressHistory,
  RunDetail,
} from '@/shared/api/contract';

export interface FitRun {
  entry: AnyRun;
  state: Signed;
  isRunning: boolean;
  /** Whether what one that has ended has is not known yet. */
  isReading: boolean;
  /** Its recipe, and that which starts at its best fit (null: none, or not read yet). */
  recipe: Options | null;
  bestFit: Options | null;
  observations: FittedObservation[];
  /** What it fits, until it has a result. */
  elements: FittedElement[];
  result: FitResult | null;
  /** Why it, or its result, cannot be read. */
  failed: string | null;
  /** The last lines that it wrote as it failed (null: it did not, or they are not known). */
  lastLines: string | null;
  /** Its progress, of one that runs or stopped, and where it stopped. */
  progress: ProgressHistory;
  stopped: string | null;
}

const NO_PROGRESS: ProgressHistory = { points: [], best: null };

export function useFitRun(entry: AnyRun | null): FitRun | null {
  const { data: detail, error, isPlaceholderData } = useRunDetail(entry);
  const isRunning = entry !== null && isGoing(entry);
  const isStopped = entry?.state === 'stopped' || entry?.state === 'paused';
  const { data: progress = NO_PROGRESS } = useRunProgress(isRunning || isStopped ? entry : null);
  if (entry === null) return null;
  const isKnown = entry.state === 'unreadable' || error !== null || detail !== undefined;
  return {
    entry,
    state: signOf(entry),
    isRunning,
    isReading: !isRunning && (!isKnown || isPlaceholderData),
    recipe: detail?.recipe ?? null,
    bestFit: detail?.best_fit_recipe ?? null,
    observations: detail?.observations ?? [],
    elements: detail?.elements ?? [],
    // One that goes on is still read as it was, for a moment
    result: isRunning ? null : (detail?.result ?? null),
    failed: problemOf(entry, detail) ?? error?.message ?? null,
    lastLines: detail?.log_end ?? null,
    progress,
    stopped: isStopped ? stoppedText(progress.points) : null,
  };
}

/** Why a run, or its result, cannot be read (null: it can, as far as is known). */
function problemOf(entry: AnyRun, detail: RunDetail | undefined): string | null {
  // One that failed before it wrote a recipe has nothing else to show
  const isBare = entry.state === 'unreadable' || detail?.recipe === null;
  const problem = isBare && 'problem' in entry ? entry.problem : null;
  return problem ?? detail?.result_problem ?? null;
}
