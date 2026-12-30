// The title over a figure, from where the figure begins
import type { ReactNode } from 'react';
import styles from './FigureTitle.module.css';

export function FigureTitle({
  title,
  about,
  end,
  isNarrow = false,
  children,
}: {
  title: ReactNode;
  // What is said of the figure beside its title
  about?: ReactNode;
  // The tools at its right end
  end?: ReactNode;
  // Whether what has no room beside the title is left out, as over a picture
  // among others
  isNarrow?: boolean;
  children?: ReactNode;
}) {
  return (
    <figcaption className={styles.title} data-narrow={isNarrow || undefined}>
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

// What a picture says if it does not show its subject as that is now, e.g. of a lens with an
// error, beside the last drawing of it
export interface PictureNote {
  text: string;
  // Whether something is wrong, not e.g. that the next drawing is on its way
  isBad: boolean;
}

// The remark on a figure that stays as it was before an error
export function BeforeError({ why }: { why: string }) {
  return (
    <Remark tone="bad" more={why}>
      before the error
    </Remark>
  );
}
