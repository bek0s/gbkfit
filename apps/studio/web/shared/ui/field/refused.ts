// The typed numbers that their fields cannot take (see NumberInput). Such a number stays in its box
// and is marked, and the value stays as it was before. ProblemCounter counts these numbers as
// errors. The user is asked before leaving the screen, because the typed text would be lost (see
// lib/unsaved).
import { useLayoutEffect, useMemo, type RefObject } from 'react';
import { useStore } from '@/shared/lib/store';
import { addLoss, losses, type Refused } from '@/shared/lib/unsaved';

export function useRefused(): Refused[] {
  const all = useStore(losses);
  return useMemo(() => all.filter((loss) => loss.kind === 'refused'), [all]);
}

// Count the number in a box as refused while there is a message that says why. null means that the
// number is fine.
export function useRefusal(
  label: string,
  message: string | null,
  element: RefObject<HTMLElement | null>,
) {
  useLayoutEffect(
    () => (message === null ? undefined : addLoss({ kind: 'refused', label, message, element })),
    [label, message, element],
  );
}
