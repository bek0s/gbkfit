import { useRef, type ReactNode } from 'react';
import { useWindowKey } from '@/shared/ui/hooks/keys';
import styles from './Finder.module.css';

// The search field over a list of parameters, which finds them by title or name. The / key moves
// the focus to the field, unless the focus is in another field. Escape clears the field and leaves
// it. The children are other filters of the list, beside the field.
export function Finder({
  query,
  onQuery,
  onLeave,
  children,
}: {
  query: string;
  onQuery: (query: string) => void;
  onLeave?: () => void;
  children?: ReactNode;
}) {
  const input = useRef<HTMLInputElement>(null);
  useWindowKey((event) => {
    if (
      event.key !== '/' ||
      (event.target instanceof HTMLElement &&
        event.target.closest('input, textarea, [contenteditable]'))
    )
      return;
    event.preventDefault();
    input.current?.focus();
  });
  return (
    <div className={styles.finder}>
      <label className={styles.field}>
        <input
          ref={input}
          value={query}
          onChange={(event) => onQuery(event.currentTarget.value)}
          placeholder="Find"
          aria-label="Find a parameter"
          onKeyDown={(event) => {
            if (event.key !== 'Escape') return;
            onQuery('');
            onLeave?.();
          }}
        />
        <kbd className={styles.key}>/</kbd>
      </label>
      {children}
    </div>
  );
}
