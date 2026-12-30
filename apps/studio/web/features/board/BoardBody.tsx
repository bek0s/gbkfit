// The room for the pictures of a view of a board. The pictures get its size.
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
  // Whether the pictures can be taller than the room
  rolls?: boolean;
  // Lines that only an exported figure of the pictures shows. The page has them elsewhere.
  caption?: string[];
  // Why the pictures could not be read. The reason shows in place of the pictures.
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
