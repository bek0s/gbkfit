// What the edits of a screen started from.
import { useRef, type RefObject } from 'react';

// The revision that edits started from (undefined: not read), of what they
// are of as it is saved now: that saved until then, as it is read again
// while there are edits. Whoever saves them says the new one.
export function useBase(
  saved: { revision: string } | undefined,
  isEdited: boolean,
): RefObject<string | undefined> {
  const base = useRef(saved?.revision);
  if (!isEdited) base.current = saved?.revision;
  return base;
}
