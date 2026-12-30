// A view of a galaxy of what the server answers (see useLastAnswer): its last
// picture, which stays, dimmed, while there is no next one or it is late, why over
// it; before any, a wait, or why there is none.
import type { ReactNode } from 'react';
import { errorText } from '@/entities/parameter/errorText';
import type { LastAnswer } from '@/shared/lib/useLast';
import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import { Waiting } from '@/shared/ui/state/Waiting';
import { useGalaxyViews } from './context';
import styles from './KeptView.module.css';
import { ViewError } from './ViewError';

export function KeptView<T>({
  answer: { data, error, isStale },
  children,
}: {
  answer: LastAnswer<T>;
  children: (data: T) => ReactNode;
}) {
  const { params } = useGalaxyViews();
  const why = error && errorText(error, params);
  if (data === undefined)
    return why ? (
      <Empty>
        <Failure>{why}</Failure>
      </Empty>
    ) : (
      <Waiting />
    );
  return (
    <div className={styles.view} data-stale={isStale || undefined}>
      {children(data)}
      {why && <ViewError message={why} />}
    </div>
  );
}
