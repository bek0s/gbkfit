// A view of a galaxy of what the server answers (see useLastAnswer): its last
// picture, which stays, dimmed, while there is no next one or it is late, why over
// it; before any, a wait, or why there is none.
import type { ReactNode } from 'react';
import { errorText } from '@/entities/parameter/errorText';
import type { LastAnswer } from '@/shared/lib/useLast';
import { Waiting } from '@/shared/ui/state/Waiting';
import { useViews } from './context';
import styles from './KeptView.module.css';
import { ViewError } from './ViewError';

export function KeptView<T>({
  answer: { data, error, isStale },
  children,
}: {
  answer: LastAnswer<T>;
  children: (data: T) => ReactNode;
}) {
  const { params } = useViews();
  if (data === undefined)
    return error ? <ViewError message={errorText(error, params)} /> : <Waiting />;
  return (
    <div className={styles.view} data-stale={isStale || undefined}>
      {children(data)}
      {error && <ViewError message={errorText(error, params)} over />}
    </div>
  );
}
