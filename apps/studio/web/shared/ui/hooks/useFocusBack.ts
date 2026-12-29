import { useEffect, useState } from 'react';

// Gives the focus back, as what takes it goes, e.g. a dialog, to what had it as that
// came, unless something else has it by then: of an entry of a menu, to the button
// of the menu
export function useFocusBack(): void {
  const [from] = useState(() => {
    const had = document.activeElement;
    const menu = had?.closest('[role="menu"]')?.getAttribute('aria-labelledby');
    return menu ? document.getElementById(menu) : had;
  });
  useEffect(
    () => () => {
      // Once the key that closed it is done: a button that had the focus already
      // would take its Enter for a click
      setTimeout(() => {
        const isFree = document.activeElement === document.body;
        if (isFree && from instanceof HTMLElement) from.focus({ preventScroll: true });
      });
    },
    [from],
  );
}
