import { useResumeRun, useStopRun } from '@/entities/run/queries';
import { isGoing } from '@/entities/run/states';
import type { AnyRun } from '@/shared/api/contract';

// The action that stops or pauses a run, and whether the user already asked for it. Null if the run
// is not waiting or running.
export function useStop(
  run: AnyRun | null,
): { onStop: (isPause?: boolean) => void; isAsked: boolean; error: Error | null } | null {
  const stop = useStopRun();
  if (run === null || !isGoing(run)) return null;
  // The mutation can still hold the state of another run: this state is ignored.
  const isOfIt = stop.variables?.runId === run.id;
  return {
    onStop: (isPause = false) => stop.mutate({ runId: run.id, isPause }),
    isAsked: run.state === 'stopping' || (isOfIt && stop.isPending),
    error: isOfIt ? stop.error : null,
  };
}

// The action that resumes a run that was paused, stopped or failed. Null if the run cannot be
// resumed, or is still going.
export function useResume(
  run: AnyRun | null,
): { onResume: () => void; isPending: boolean; error: Error | null } | null {
  const resume = useResumeRun();
  if (run === null || isGoing(run) || !('can_resume' in run) || !run.can_resume) return null;
  // As in useStop
  const isOfIt = resume.variables === run.id;
  return {
    onResume: () => resume.mutate(run.id),
    isPending: isOfIt && resume.isPending,
    error: isOfIt ? resume.error : null,
  };
}
