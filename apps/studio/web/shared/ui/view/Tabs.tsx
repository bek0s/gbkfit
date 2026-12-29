import { useRef, type ReactNode } from 'react';
import styles from './Tabs.module.css';

// What a side of the screen shows, one of a few, as tabs in a line, the
// one shown underlined (none, if it is of other tabs); the arrow keys move
// along them
export function Tabs<T extends string>({
  items,
  value,
  onChange,
  label,
}: {
  items: { value: T; label: string; count?: ReactNode; title?: string; disabled?: boolean }[];
  value: T | null;
  onChange: (value: T) => void;
  label: string;
}) {
  const list = useRef<HTMLDivElement>(null);
  const step = (by: number) => {
    const buttons = [...list.current!.querySelectorAll<HTMLButtonElement>('button:not(:disabled)')];
    const next =
      buttons[
        (buttons.indexOf(document.activeElement as HTMLButtonElement) + by + buttons.length) %
          buttons.length
      ];
    next?.focus();
    next?.click();
  };
  const first = items.find((item) => !item.disabled)?.value;
  const inTabOrder = items.some((item) => item.value === value) ? value : first;
  return (
    // oxlint-disable-next-line jsx-a11y/interactive-supports-focus -- its tabs take the focus
    <div
      ref={list}
      className={styles.tabs}
      role="tablist"
      aria-label={label}
      onKeyDown={(event) => {
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
        event.preventDefault();
        step(event.key === 'ArrowRight' ? 1 : -1);
      }}
    >
      {items.map((item) => (
        <button
          key={item.value}
          type="button"
          role="tab"
          className={styles.tab}
          aria-selected={item.value === value}
          tabIndex={item.value === inTabOrder ? 0 : -1}
          title={item.title}
          disabled={item.disabled}
          onClick={() => onChange(item.value)}
        >
          <TabText text={item.label} />
          {item.count !== undefined && <small>{item.count}</small>}
        </button>
      ))}
    </div>
  );
}

// The text of a tab, as wide as it is bold, so that no tab moves as another
// is chosen
export const TabText = ({ text }: { text: string }) => (
  <span className={styles.text} data-text={text}>
    {text}
  </span>
);
