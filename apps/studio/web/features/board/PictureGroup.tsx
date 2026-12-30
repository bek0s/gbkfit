// A group of pictures of a board, e.g. those of a cut. Its title is over the pictures, with a text
// and other controls beside it.
import type { ReactNode } from 'react';
import styles from './PictureGroup.module.css';

// The height of the title in px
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
