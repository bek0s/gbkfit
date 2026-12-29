import type { FitProgress } from '@/shared/api/contract';
import { duration, grouped } from '@/shared/lib/format';
import styles from './ProgressBar.module.css';

// How far a running fit is: a bar filled to its fraction, of a fitter of a fixed length,
// else a moving one, of a fitter that stops at a tolerance, and of the uncertainty after
// it; in numbers on hover, with its time so far
export function ProgressBar({ progress }: { progress: FitProgress | null }) {
  const { total = null, done = null } = progress ?? {};
  const percent =
    total !== null && total > 0 && done !== null ? Math.floor((100 * done) / total) : null;
  const text = progress === null ? 'Starting' : progressText(progress, percent);
  return (
    <span
      className={styles.bar}
      title={progress === null ? text : `${text}, ${duration(progress.elapsed)}`}
      data-moving={percent === null || undefined}
      role="progressbar"
      aria-valuenow={percent ?? undefined}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-label="How far the fit is"
    >
      <i style={percent === null ? undefined : { width: `${percent}%` }} />
    </span>
  );
}

function progressText(progress: FitProgress, percent: number | null): string {
  if (percent !== null)
    return `${percent}%, ${grouped(progress.done!)} of ${grouped(progress.total!)} ${progress.unit}`;
  const stage = progress.stage === 'uncertainty' ? 'Uncertainty, ' : '';
  return `${stage}${grouped(progress.nevals)} evaluations`;
}
