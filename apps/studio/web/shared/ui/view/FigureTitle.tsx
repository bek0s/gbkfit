// The title over a figure, from where the figure begins
import type { ReactNode } from 'react';
import styles from './FigureTitle.module.css';

// about: what is said of the figure beside its title; end: the tools at its
// right end
export function FigureTitle({
  title,
  about,
  end,
  children,
}: {
  title: ReactNode;
  about?: ReactNode;
  end?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <figcaption className={styles.title}>
      <b>{title}</b>
      {about && <span>{about}</span>}
      {children}
      {end && <span className={styles.end}>{end}</span>}
    </figcaption>
  );
}

// What is said of a figure beside its title, in a colour if something is
// wrong with it (more: all of it, on hover)
export function Remark({
  tone,
  more,
  children,
}: {
  tone?: 'bad' | 'warn';
  more?: string;
  children: ReactNode;
}) {
  return (
    <span className={styles.remark} data-tone={tone} title={more}>
      {children}
    </span>
  );
}

// The remark on a figure that stays as it was before an error
export function BeforeError({ why }: { why: string }) {
  return (
    <Remark tone="bad" more={why}>
      before the error
    </Remark>
  );
}
