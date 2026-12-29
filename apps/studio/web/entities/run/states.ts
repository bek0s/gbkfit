// What a run is, as people read it: its name, its state as a word and a
// sign, its result in a few numbers, and what is wrong with it.
import { upperFirst } from '@mantine/hooks';
import type {
  AnyRun,
  EndedRun,
  FitWarning,
  ProgressChanged,
  RunStatistics,
} from '@/shared/api/contract';

/** A run that has a result, which one that was stopped can have too. */
export type FittedRun = EndedRun & { fitter: string; statistics: RunStatistics };

export function hasResult(run: AnyRun): run is FittedRun {
  return 'statistics' in run && run.statistics !== null;
}

/** Whether a run waits, starts or runs. */
export function isGoing({ state }: AnyRun): boolean {
  return ['queued', 'starting', 'running', 'stopping'].includes(state);
}

/** Runs with the last report of one of them, if it still runs. */
export function withProgress<R extends AnyRun>(
  runs: R[],
  { run_id: runId, progress }: ProgressChanged,
): R[] {
  return runs.map((one) => (one.id === runId && 'progress' in one ? { ...one, progress } : one));
}

/**
 * What is wrong with a fit, of the warnings of its result: not that its errors
 * are too small, which its statistics say.
 */
export function warningsOfFit({ warnings }: { warnings: FitWarning[] }): FitWarning[] {
  return warnings.filter(({ kind }) => kind !== 'small_errors');
}

/** Whether the fit of a run converged, by its result. */
export function hasConverged({ warnings }: FittedRun): boolean {
  return !warnings.some(({ kind }) => kind === 'not_converged');
}

/** A run among those of its fit (e.g. 'Run 2'). */
export function nameOf({ number }: Pick<AnyRun, 'number'>): string {
  return `Run ${number}`;
}

/** The same within a sentence (e.g. 'run 2'). */
export const nameInSentence = (run: Pick<AnyRun, 'number'>) => nameOf(run).toLowerCase();

// The word and the sign of each state, and how it looks (see RunSign.module.css)
const SIGNS: Record<AnyRun['state'], [word: string, sign: string, look: string]> = {
  queued: ['Waiting', '◌', 'queued'],
  starting: ['Running', '●', 'running'],
  running: ['Running', '●', 'running'],
  stopping: ['Running', '●', 'running'],
  complete: ['Done', '✓', 'complete'],
  paused: ['Paused', '❚❚', 'paused'],
  stopped: ['Stopped', '■', 'stopped'],
  failed: ['Failed', '✕', 'failed'],
  unreadable: ['Unreadable', '✕', 'failed'],
};

export interface Signed {
  word: string;
  sign: string;
  /** How it looks: 'warned' of one that is done with something wrong. */
  state: string;
  /** Why it failed, or all that is wrong with it, in lines (null: nothing). */
  warning: string | null;
}

/** The state of a run, as a word and a sign (never colour alone). */
export function signOf(run: AnyRun): Signed {
  const [word, sign, state] = SIGNS[run.state];
  if ('problem' in run && run.problem !== null) return { word, sign, state, warning: run.problem };
  const warnings = run.state === 'complete' ? warningsOfFit(run) : [];
  const warned = warnedText(warnings);
  return warned === null
    ? { word, sign, state, warning: null }
    : {
        word: upperFirst(warned),
        sign: '!',
        state: 'warned',
        warning: warnings.map(({ message }) => message).join('\n'),
      };
}

/**
 * The worst of what is wrong with a result, in a few words, and how much
 * more is (null: nothing).
 */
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
};
