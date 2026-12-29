// The picture of a screen beside its sheet. Over it are its bars, the same
// on every screen: what can be seen, a tab each (see ViewTabs), and under
// them the tools (see ToolBar).
import clsx from 'clsx';
import type { ReactNode } from 'react';
import styles from './Picture.module.css';

// stale: what it draws is of before an error, and is dimmed. If only a part
// of it is, data-stale is on the element of that part.
export function Picture({
  label,
  className,
  stale,
  children,
}: {
  label: string;
  className?: string;
  stale?: boolean;
  children: ReactNode;
}) {
  return (
    <section
      className={clsx(styles.picture, className)}
      aria-label={label}
      data-stale={stale || undefined}
    >
      {children}
    </section>
  );
}

// What is under the bars: the figures, one under the other
export function PictureBody({
  className,
  stale,
  children,
}: {
  className?: string;
  stale?: boolean;
  children: ReactNode;
}) {
  return (
    <div
      className={clsx(styles.body, className)}
      data-part="picture-body"
      data-stale={stale || undefined}
    >
      {children}
    </div>
  );
}
