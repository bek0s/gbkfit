import { useEffect } from 'react';

// Whether the Space key is held down outside of a field. A drag then moves the picture, as in image
// editors.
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

// Follow the Space key. The page has one listener for it, however many components call this.
export function useSpace() {
  useEffect(follow, []);
}
