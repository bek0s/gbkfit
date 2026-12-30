// A view that shows an answer of the server. The last picture stays, dimmed, while a new answer is
// late or if it has failed, and an error is written over it. Before the first picture there is a
// sign that it is on its way, or the error.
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
