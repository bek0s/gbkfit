// The numbers typed in the boxes of the page that are none their fields
// can take (see NumberInput): each stays as typed, marked, while its value
// is still the one before it. They are counted with the errors of the
// screen (see ProblemCounter), and leaving it asks first, as what is typed
// goes with the page (see lib/unsaved).
import { useLayoutEffect, useMemo, type RefObject } from 'react';
import { useStore } from '@/shared/lib/store';
import { addLoss, losses, type Refused } from '@/shared/lib/unsaved';

export function useRefused(): Refused[] {
  const all = useStore(losses);
  return useMemo(() => all.filter((loss) => loss.kind === 'refused'), [all]);
}

// Counts the number typed in a box while it is refused (message: why;
// null: it is not)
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
