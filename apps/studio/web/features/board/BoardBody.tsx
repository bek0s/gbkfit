// The room of the pictures of a view of a board, which are given its size.
import { useElementSize } from '@mantine/hooks';
import type { ReactNode } from 'react';
import type { Room } from './layout';
import { useBoardTools } from './tools';

export function BoardBody({
  rolls = false,
  caption = [],
  children,
}: {
  // Whether the pictures can be taller than it
  rolls?: boolean;
  // What only a figure of them says, as the page has it elsewhere
  caption?: string[];
  children: (room: Room) => ReactNode;
}) {
  const { ref, width, height } = useElementSize();
  const { pictures } = useBoardTools();
  return (
    <div className="board-body" data-rolls={rolls || undefined}>
      <div className="board-room" ref={ref} aria-hidden="true" />
      <div className="board-pictures" ref={pictures}>
        {width > 0 && children({ width, height })}
        {caption.length > 0 && (
          <p className="board-caption" data-export="only">
            {caption.join(' · ')}
          </p>
        )}
      </div>
    </div>
  );
}
