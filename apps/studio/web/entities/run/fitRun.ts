// The content of the page of a run: what is known of the run, what is still being read, and why
// something cannot be read.
import type {
  AnyRun,
  FitResult,
  FittedElement,
  FittedObservation,
  ProgressHistory,
  RunDetail,
} from '@/shared/api/contract';
import type { Options } from '@/shared/lib/options';
import { stoppedText } from './progress';
import { useRunDetail, useRunProgress } from './queries';
import { isGoing, signOf, type Signed } from './states';

export interface FitRun {
  entry: AnyRun;
  state: Signed;
  isRunning: boolean;
  /** Whether the run has ended, but its content is not known yet. */
  isReading: boolean;
  /**
   * The recipe of the run, and the recipe that starts at the best fit; null if there is none or it
   * is not read yet.
   */
  recipe: Options | null;
  bestFit: Options | null;
  observations: FittedObservation[];
  /** The parameters that are fitted, for a run without a result. */
  elements: FittedElement[];
  result: FitResult | null;
  /** Why the run or its result cannot be read. */
  failed: string | null;
  /**
   * The last lines of the output of a failed run; null for other runs, or if they are not known.
   */
  lastLines: string | null;
  /**
   * The progress of a run that is running or was stopped, and the point at which it was stopped.
   */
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
    // A run that was resumed has its old result until it is read again, so the result is left out
    result: isRunning ? null : (detail?.result ?? null),
    failed: problemOf(entry, detail) ?? error?.message ?? null,
    lastLines: detail?.log_end ?? null,
    progress,
    stopped: isStopped ? stoppedText(progress.points) : null,
  };
}

/** Why a run or its result cannot be read; null if no reason is known. */
function problemOf(entry: AnyRun, detail: RunDetail | undefined): string | null {
  // A run that failed before it wrote a recipe has nothing else to show
  const isBare = entry.state === 'unreadable' || detail?.recipe === null;
  const problem = isBare && 'problem' in entry ? entry.problem : null;
  return problem ?? detail?.result_problem ?? null;
}
