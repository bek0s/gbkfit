// A run of a fit on the page: the sign of its state, what stops it, what
// resumes one that stopped, and what deletes it.
import { useEffect } from 'react';
import { useComparing } from '@/entities/comparison/comparison';
import { isGoing, type RunEntry, type runState } from '@/entities/fit/runs';
import { isObject } from '@/entities/library/schema';
import { NamedList } from '@/features/blocks/BlockMenu';
import { useOlder } from '@/features/projects/OlderProject';
import {
  useDeleteRun,
  useFitterKinds,
  usePiece,
  useStopJob,
  useStopRun,
  useSubmitJob,
} from '@/shared/api/queries';
import { Button } from '@/shared/ui/button/Button';
import { Dialog } from '@/shared/ui/overlay/overlays';
import { Named } from '@/shared/ui/text/Named';

// The sign of the state of a run, in its colour, with what it says on
// hover: its word (or what is wrong with it) and what is said of it
export function RunSign({
  word,
  sign,
  state,
  warning,
  note,
}: ReturnType<typeof runState> & { note?: string | null }) {
  return (
    <span
      className="run-state-sign"
      role="img"
      data-state={state}
      aria-label={word}
      title={[warning ?? word, note].filter(Boolean).join('\n')}
    >
      {sign}
    </span>
  );
}

type Products = { kind?: unknown; path?: unknown }[];

// Whether a run (null: none) that ends before it is done can go on from
// there, by the log of its evaluations. That of a least-squares fit cannot
// take the place of its evaluations: only its bootstrap goes on.
export function useCanGoOn(run: string | null, products: Products): boolean {
  const older = useOlder();
  const of = (kind: string) => products.find((p) => p.kind === kind);
  const logged = run !== null && !older && of('evaluations') !== undefined;
  const config = of('config');
  const recipe = usePiece(logged && config ? `${run}/${String(config.path)}` : null).data;
  const kinds = useFitterKinds().data;
  if (!logged || kinds === undefined || !isObject(recipe) || !isObject(recipe.fitter)) return false;
  const { fitter } = recipe;
  // (of a fitter that runs another, that of the other)
  const types = [fitter.type, isObject(fitter.local) ? fitter.local.type : undefined];
  const residuals = kinds.some(
    (kind) => types.includes(kind.type) && kind.needs.includes('residuals'),
  );
  return !residuals || of('bootstrap_log') !== undefined;
}

// What stops a run, or pauses it (null: it does not wait or run), and
// whether it was asked to; of one that is not running yet, its job
export function useStop(
  entry: RunEntry | null,
): { onStop: (pause?: boolean) => void; isAsked: boolean; error: Error | null } | null {
  const run = useStopRun();
  const job = useStopJob();
  const isRunning = entry?.isRunning === true;
  const { reset } = run;
  // (once it stopped, it can go on, and be stopped again)
  useEffect(() => {
    if (!isRunning) reset();
  }, [isRunning, reset]);
  if (entry === null || !isGoing(entry)) return null;
  const { isIdle, error } = isRunning ? run : job;
  return {
    onStop: (pause = false) =>
      isRunning ? run.mutate({ run: entry.run!, pause }) : job.mutate(entry.job!.id),
    isAsked: !isIdle && error === null,
    error,
  };
}

// What resumes a run that was paused, stopped before its end or failed
// (null: it cannot, or is not one)
export function useResume(
  run: string | null,
  state: string,
  products: Products,
): { onResume: () => void; isPending: boolean; error: Error | null } | null {
  const submit = useSubmitJob();
  const ended = ['paused', 'stopped', 'interrupted', 'failed'].includes(state);
  const canGoOn = useCanGoOn(ended ? run : null, products);
  if (!canGoOn || run === null) return null;
  return {
    onResume: () => submit.mutate({ task: 'resume', options: { output_dir: run }, preview: false }),
    isPending: submit.isPending,
    error: submit.error,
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
  entry: RunEntry & { run: string };
  onClose: () => void;
  onDeleted: () => void;
}) {
  const remove = useDeleteRun(project);
  const comparing = useComparing(project, [entry.run]);
  return (
    <Dialog
      title={
        <>
          Delete run {entry.number} of <Named>{entry.setup}</Named>?
        </>
      }
      onClose={onClose}
    >
      <div className="dialog-form">
        {comparing.length > 0 && (
          <p>
            Compared in <NamedList names={comparing} />
          </p>
        )}
        {remove.error && <p className="error">{remove.error.message}</p>}
        <div className="dialog-actions">
          <Button onClick={onClose}>Cancel</Button>
          <Button
            kind="danger"
            disabled={remove.isPending}
            onClick={() => remove.mutate(entry.run, { onSuccess: onDeleted })}
          >
            Delete
          </Button>
        </div>
      </div>
    </Dialog>
  );
}
