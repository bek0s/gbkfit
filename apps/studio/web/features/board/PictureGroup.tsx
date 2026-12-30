// A group of pictures of a board, e.g. those of a cut: its title over them,
// what is said of it, and what else goes beside it.
import type { ReactNode } from 'react';
import styles from './PictureGroup.module.css';

// The height of the title (px)
export const HEAD = 30;

export function PictureGroup({
  title,
  about,
  hint,
  beside,
  children,
}: {
  title: string;
  about?: string;
  hint?: string;
  beside?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section>
      <header className={styles.head} title={hint}>
        <h2>{title}</h2>
        {about && <span>{about}</span>}
        {beside}
      </header>
      {children}
    </section>
  );
}
