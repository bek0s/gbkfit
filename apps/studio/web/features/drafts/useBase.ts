// The revision of the file that the edits of a screen started from.
import { useRef, type RefObject } from 'react';

// Return the revision of the file that the edits started from, in a ref; undefined if the file is
// not read. While there are edits, the ref keeps its revision, also if the file is read again. The
// code that saves the edits sets the new revision.
export function useBase(
  saved: { revision: string } | undefined,
  isEdited: boolean,
): RefObject<string | undefined> {
  const base = useRef(saved?.revision);
  if (!isEdited) base.current = saved?.revision;
  return base;
}
