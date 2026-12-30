// The picture of a screen, beside its sheet. On every screen it has the same bars at the top: the
// tabs of its views (see ViewTabs), and under them the tools (see ToolBar).
import clsx from 'clsx';
import type { ReactNode } from 'react';
import styles from './Picture.module.css';

// The whole picture. `stale` dims the drawing if it shows the state before an error. If only a part
// of the picture is out of date, that part has the attribute data-stale instead.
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

// The figures under the bars, one under the other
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
