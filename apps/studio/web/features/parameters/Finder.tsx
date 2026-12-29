import { useRef, type ReactNode } from 'react';
import { useWindowKey } from '@/shared/ui/hooks/keys';
import styles from './Finder.module.css';

// The field that finds parameters by their titles or names, over a list of them;
// / goes to it from anywhere on the page but a field, and Escape clears it and
// leaves it. Beside it is what else of the list is chosen.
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
