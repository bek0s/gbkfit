// What a board gives to the bar and the body of each of its views
import { createContext, useContext, type ReactNode, type RefObject } from 'react';
import type { MenuEntry } from '@/shared/ui/overlay/entries';

interface Tools {
  // The tools that come first in the bar of a view of the observation, e.g. the choice of the
  // observation
  first: ReactNode;
  // The exports of the board
  exports: MenuEntry[];
  // The element of the pictures of the view. An exported figure is made from it.
  pictures: RefObject<HTMLDivElement | null>;
}

export const BoardTools = createContext<Tools | null>(null);

export function useBoardTools(): Tools {
  const tools = useContext(BoardTools);
  if (tools === null) throw new Error('a view of a board is out of its board');
  return tools;
}
