import { useEffect } from 'react';

// Whether Space is held, but not as it is typed in a field: a drag then pans,
// as in the editors of images
const space = { isHeld: false, isFollowed: false };

export const isSpaceHeld = (): boolean => space.isHeld;

const TYPED_IN = 'input, textarea, select, button, [contenteditable]';

function follow() {
  if (space.isFollowed) return;
  space.isFollowed = true;
  const isTyped = ({ target }: Event) =>
    target instanceof HTMLElement && target.closest(TYPED_IN) !== null;
  window.addEventListener('keydown', (event) => {
    if (event.code === 'Space' && !isTyped(event)) space.isHeld = true;
  });
  window.addEventListener('keyup', (event) => {
    if (event.code === 'Space') space.isHeld = false;
  });
  window.addEventListener('blur', () => {
    space.isHeld = false;
  });
}

// Follow it, once for the whole page
export function useSpace() {
  useEffect(follow, []);
}
