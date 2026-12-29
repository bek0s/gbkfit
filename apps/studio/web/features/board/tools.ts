// What a board gives the bar and the body of each of its views.
import { createContext, useContext, type ReactNode, type RefObject } from 'react';
import type { MenuEntry } from '@/shared/ui/overlay/entries';

interface Tools {
  // The first of those of an observation, e.g. which is shown
  first: ReactNode;
  // What the board exports
  exports: MenuEntry[];
  // The pictures of the view, which its figure is of
  pictures: RefObject<HTMLDivElement | null>;
}

export const BoardTools = createContext<Tools | null>(null);

export function useBoardTools(): Tools {
  const tools = useContext(BoardTools);
  if (tools === null) throw new Error('a view of a board is out of its board');
  return tools;
}
