// The state of a run for the user: a word and a sign, the result in a few numbers, and the
// warnings.
import { upperFirst } from '@mantine/hooks';
import type {
  AnyRun,
  EndedRun,
  FitWarning,
  ProgressChanged,
  RunStatistics,
} from '@/shared/api/contract';

/** A run with a result. A stopped run can also have a result. */
export type FittedRun = EndedRun & { fitter: string; statistics: RunStatistics };

export function hasResult(run: AnyRun): run is FittedRun {
  return 'statistics' in run && run.statistics !== null;
}

/** Whether a run is waiting, starting, running or stopping. */
export function isGoing({ state }: AnyRun): boolean {
  return ['queued', 'starting', 'running', 'stopping'].includes(state);
}

/** The runs with a new report of the progress of one of them, if it is still running. */
export function withProgress<R extends AnyRun>(
  runs: R[],
  { run_id: runId, progress }: ProgressChanged,
): R[] {
  return runs.map((one) => (one.id === runId && 'progress' in one ? { ...one, progress } : one));
}

/**
 * The warnings of a result about how its fit ended. The warning about errors that are too small is
 * left out.
 */
export function warningsOfFit({ warnings }: { warnings: FitWarning[] }): FitWarning[] {
  return warnings.filter(({ kind }) => kind !== 'small_errors');
}

/** Whether the fit of a run has converged. */
export function hasConverged({ warnings }: FittedRun): boolean {
  return !warnings.some(({ kind }) => kind === 'not_converged');
}

/** The word and the sign of a state. */
interface StateSigned {
  word: string;
  sign: string;
  /**
   * The look of the sign (see RunSign.module.css). 'warned' is for a complete run with warnings.
   */
  state: 'queued' | 'running' | 'complete' | 'paused' | 'stopped' | 'failed' | 'warned';
}

const RUNNING: StateSigned = { word: 'Running', sign: '●', state: 'running' };

/** The sign of each state, whatever the result is (see signOf). */
export const SIGNS: Record<AnyRun['state'], StateSigned> = {
  queued: { word: 'Waiting', sign: '◌', state: 'queued' },
  starting: RUNNING,
  running: RUNNING,
  stopping: RUNNING,
  complete: { word: 'Done', sign: '✓', state: 'complete' },
  paused: { word: 'Paused', sign: '❚❚', state: 'paused' },
  stopped: { word: 'Stopped', sign: '■', state: 'stopped' },
  failed: { word: 'Failed', sign: '✕', state: 'failed' },
  unreadable: { word: 'Unreadable', sign: '✕', state: 'failed' },
};

export interface Signed extends StateSigned {
  /** Why the run failed, or all its warnings, one in a line; null if there is nothing. */
  warning: string | null;
}

/** The state of a run as a word and a sign, so that it never depends on the colour alone. */
export function signOf(run: AnyRun): Signed {
  const plain = SIGNS[run.state];
  if ('problem' in run && run.problem !== null) return { ...plain, warning: run.problem };
  const warnings = run.state === 'complete' ? run.warnings : [];
  const warned = warnedText(warnings);
  return warned === null
    ? { ...plain, warning: null }
    : {
        word: upperFirst(warned),
        sign: '!',
        state: 'warned',
        warning: warnings.map(({ message }) => message).join('\n'),
      };
}

/** The worst warning in a few words, with the number of the others; null if there is none. */
export function warnedText(warnings: Pick<FitWarning, 'kind' | 'message'>[]): string | null {
  if (warnings.length === 0) return null;
  const [{ kind, message }] = warnings;
  return `${WARNED[kind] ?? message}${warnings.length > 1 ? ` +${warnings.length - 1}` : ''}`;
}

const WARNED: Partial<Record<string, string>> = {
  no_light: 'no light on the data',
  not_converged: 'not converged',
  not_minimum: 'not at a minimum',
  unconstrained: 'not constrained',
  limits: 'at a limit',
  small_errors: 'errors too small',
  light_cut: 'light cut off',
  unsolved: 'stars without a solution',
};
