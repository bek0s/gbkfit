// What the lists of parameters share (of a galaxy, of a new run, of a run):
// what finds one, over the list, and what the keys do, under it.
import { useEffect, useRef, type ReactNode } from 'react';

// The field that finds parameters by their titles or names; / goes to it
// from anywhere on the page but a field, and Escape clears it and leaves it
// (onLeave); beside it, what else of the list is chosen
export function Finder({ query, onQuery, onLeave, children }: { query: string; onQuery: (query: string) => void; onLeave?: () => void; children?: ReactNode }) {
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.key !== '/' || (event.target instanceof HTMLElement && event.target.closest('input, textarea, [contenteditable]'))) return;
      event.preventDefault();
      input.current?.focus();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
  return (
    <div className="gp-finder">
      <label className="gp-find">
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
        <kbd className="gp-kbd">/</kbd>
      </label>
      {children}
    </div>
  );
}

// Keys, and what they do
export function Keys({ keys, children }: { keys: string[]; children: ReactNode }) {
  return (
    <span>
      {keys.map((key) => (
        <kbd key={key} className="gp-kbd">
          {key}
        </kbd>
      ))}
      {children}
    </span>
  );
}
