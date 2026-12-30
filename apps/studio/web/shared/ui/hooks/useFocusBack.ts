import { useEffect, useState } from 'react';

// Give the focus back when a component that takes it goes away, e.g. a dialog. The focus goes to
// the element that had it before, unless something else has taken it by then. If that element was
// an entry of a menu, the button of the menu gets the focus.
export function useFocusBack(): void {
  const [from] = useState(() => {
    const had = document.activeElement;
    const menu = had?.closest('[role="menu"]')?.getAttribute('aria-labelledby');
    return menu ? document.getElementById(menu) : had;
  });
  useEffect(
    () => () => {
      // Wait until the key that closed the component is done. Otherwise a button that gets the
      // focus takes the Enter key for a click.
      setTimeout(() => {
        const isFree = document.activeElement === document.body;
        if (isFree && from instanceof HTMLElement) from.focus({ preventScroll: true });
      });
    },
    [from],
  );
}
