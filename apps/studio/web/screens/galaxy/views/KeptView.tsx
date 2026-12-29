// A view of a galaxy of what the server answers (see useLastAnswer): its last
// picture, which stays, dimmed, while there is no next one, why over it; before
// any, a wait, or why there is none.
import type { ReactNode } from 'react';
import { Waiting } from '@/shared/ui/state/Waiting';
import styles from './KeptView.module.css';
import { ViewError } from './ViewError';

export function KeptView<T>({
  of,
  error,
  children,
}: {
  // What the last picture is of (undefined: none yet)
  of: T | undefined;
  error: Error | null;
  children: (of: T) => ReactNode;
}) {
  if (of === undefined) return error ? <ViewError message={error.message} /> : <Waiting />;
  return (
    <div className={styles.view} data-stale={error !== null || undefined}>
      {children(of)}
      {error && <ViewError message={error.message} over />}
    </div>
  );
}
