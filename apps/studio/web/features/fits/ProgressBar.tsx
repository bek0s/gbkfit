import type { FitProgress } from '@/shared/api/contract';
import { duration, grouped } from '@/shared/lib/format';
import styles from './ProgressBar.module.css';

// The progress of a running fit. The bar is filled to a fraction if the fitter has a known number
// of steps. It moves without a fraction if the fitter stops at a tolerance, or while the errors are
// estimated. The tooltip has the numbers and the time so far.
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
