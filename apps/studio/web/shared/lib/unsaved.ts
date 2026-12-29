// Whether the screen has edits not saved: what leaves it asks first (see
// project/place), and so does the browser, as the page is closed or loaded
// again.
import { useEffect } from 'react';

// (one of each part of the screen that has edits)
const edited = new Set<symbol>();

export const hasUnsaved = () => edited.size > 0;

// (as the user leaves the screen all the same)
export const forgetUnsaved = () => edited.clear();

export function useUnsaved(isUnsaved: boolean) {
  useEffect(() => {
    if (!isUnsaved) return;
    const own = Symbol();
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    edited.add(own);
    window.addEventListener('beforeunload', warn);
    return () => {
      edited.delete(own);
      window.removeEventListener('beforeunload', warn);
    };
  }, [isUnsaved]);
}
