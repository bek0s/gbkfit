// What a run is, as people read it: its state as a word and a sign, its result in a few numbers, and what is wrong with it.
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

/** The word and the sign of a state. */
interface StateSigned {
  word: string;
  sign: string;
  /** How it looks (see RunSign.module.css): 'warned' of one that is done with something wrong. */
  state: 'queued' | 'running' | 'complete' | 'paused' | 'stopped' | 'failed' | 'warned';
}

const RUNNING: StateSigned = { word: 'Running', sign: '●', state: 'running' };

/** Those of each state of a run, whatever its result (see signOf). */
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
  /** Why it failed, or all that is wrong with it, in lines (null: nothing). */
  warning: string | null;
}

/** The state of a run, as a word and a sign (never colour alone). */
export function signOf(run: AnyRun): Signed {
  const plain = SIGNS[run.state];
  if ('problem' in run && run.problem !== null) return { ...plain, warning: run.problem };
  const warnings = run.state === 'complete' ? warningsOfFit(run) : [];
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
