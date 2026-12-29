import { useResumeRun, useStopRun } from '@/entities/run/queries';
import { isGoing } from '@/entities/run/states';
import type { AnyRun } from '@/shared/api/contract';

// What stops a run, or pauses it, and whether it was asked to; null: it neither waits nor
// runs
export function useStop(
  run: AnyRun | null,
): { onStop: (isPause?: boolean) => void; isAsked: boolean; error: Error | null } | null {
  const stop = useStopRun();
  if (run === null || !isGoing(run)) return null;
  // What is said of another run is not of this one
  const isOfIt = stop.variables?.runId === run.id;
  return {
    onStop: (isPause = false) => stop.mutate({ runId: run.id, isPause }),
    isAsked: run.state === 'stopping' || (isOfIt && stop.isPending),
    error: isOfIt ? stop.error : null,
  };
}

// What resumes a run that was paused, stopped before its end or failed; null: it cannot go
// on, or has not ended
export function useResume(
  run: AnyRun | null,
): { onResume: () => void; isPending: boolean; error: Error | null } | null {
  const resume = useResumeRun();
  if (run === null || isGoing(run) || !('can_resume' in run) || !run.can_resume) return null;
  // As of a stop
  const isOfIt = resume.variables === run.id;
  return {
    onResume: () => resume.mutate(run.id),
    isPending: isOfIt && resume.isPending,
    error: isOfIt ? resume.error : null,
  };
}
