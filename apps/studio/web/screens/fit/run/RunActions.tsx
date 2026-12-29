// A run of a fit on the page: the sign of its state, what stops it, what
// resumes one that stopped, and what deletes it.
import { useComparing } from '@/entities/comparison/comparison';
import { useDeleteRun, useResumeRun, useStopRun } from '@/entities/run/queries';
import { isGoing, type Signed } from '@/entities/run/states';
import { NamedList } from '@/features/blocks/BlockMenu';
import type { AnyRun } from '@/shared/api/contract';
import { FormDialog } from '@/shared/ui/overlay/Dialog';
import { Named } from '@/shared/ui/text/Named';
import styles from './RunActions.module.css';

// The sign of the state of a run, in its colour, with what it says on
// hover: its word (or what is wrong with it) and what is said of it
export function RunSign({ word, sign, state, warning, note }: Signed & { note?: string | null }) {
  return (
    <span
      className={styles.sign}
      role="img"
      data-state={state}
      aria-label={word}
      title={[warning ?? word, note].filter(Boolean).join('\n')}
    >
      {sign}
    </span>
  );
}

// What stops a run, or pauses it (null: it does not wait or run), and
// whether it was asked to
export function useStop(
  run: AnyRun | null,
): { onStop: (pause?: boolean) => void; isAsked: boolean; error: Error | null } | null {
  const stop = useStopRun();
  if (run === null || !isGoing(run)) return null;
  // (what is said of another run is not of this one)
  const isOfIt = stop.variables?.run === run.run;
  return {
    onStop: (pause = false) => stop.mutate({ run: run.run, pause }),
    isAsked: run.state === 'stopping' || (isOfIt && stop.isPending),
    error: isOfIt ? stop.error : null,
  };
}

// What resumes a run that was paused, stopped before its end or failed
// (null: it cannot go on, or has not ended)
export function useResume(
  run: AnyRun | null,
): { onResume: () => void; isPending: boolean; error: Error | null } | null {
  const resume = useResumeRun();
  if (run === null || isGoing(run) || !('can_resume' in run) || !run.can_resume) return null;
  return {
    onResume: () => resume.mutate(run.run),
    isPending: resume.isPending,
    error: resume.error,
  };
}

// What deletes a run, once it is confirmed: the comparisons that compare it
// lose it
export function DeleteRunDialog({
  project,
  entry,
  onClose,
  onDeleted,
}: {
  project: string;
  entry: AnyRun;
  onClose: () => void;
  onDeleted: () => void;
}) {
  const remove = useDeleteRun();
  const comparing = useComparing(project, [entry.run]);
  return (
    <FormDialog
      title={
        <>
          Delete run {entry.number} of <Named>{entry.setup}</Named>?
        </>
      }
      action="Delete"
      kind="danger"
      disabled={remove.isPending}
      error={remove.error}
      onSubmit={() => remove.mutate(entry.run, { onSuccess: onDeleted })}
      onClose={onClose}
    >
      {comparing.length > 0 && (
        <p>
          Compared in <NamedList names={comparing} />
        </p>
      )}
    </FormDialog>
  );
}
