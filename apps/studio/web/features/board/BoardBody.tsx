// The room of the pictures of a view of a board, which are given its size.
import { useElementSize } from '@mantine/hooks';
import type { ReactNode } from 'react';
import { Failure } from '@/shared/ui/state/Note';
import styles from './BoardBody.module.css';
import type { Room } from './layout';
import { useBoardTools } from './tools';

export function BoardBody({
  rolls = false,
  caption = [],
  failed,
  children,
}: {
  // Whether the pictures can be taller than it
  rolls?: boolean;
  // What only a figure of them says, as the page has it elsewhere
  caption?: string[];
  // Why its pictures could not be read, which shows in their place
  failed?: string;
  children: (room: Room) => ReactNode;
}) {
  const { ref, width, height } = useElementSize();
  const { pictures } = useBoardTools();
  return (
    <div className={styles.body} data-rolls={rolls || undefined}>
      <div className={styles.room} ref={ref} aria-hidden="true" />
      <div className={styles.pictures} ref={pictures}>
        {failed !== undefined ? (
          <Failure>{failed}</Failure>
        ) : (
          width > 0 && children({ width, height })
        )}
        {caption.length > 0 && (
          <p className={styles.caption} data-export="only">
            {caption.join(' · ')}
          </p>
        )}
      </div>
    </div>
  );
}
