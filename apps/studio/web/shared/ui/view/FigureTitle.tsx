// The title over a figure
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
  // A remark beside the title
  about?: ReactNode;
  // The tools at the right end
  end?: ReactNode;
  // Whether text that does not fit beside the title is cut off, e.g. over one of several pictures
  // side by side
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

// A remark beside the title of a figure, with a colour if something is wrong. `more` is the full
// text, shown as a tooltip.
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

// A remark on a picture that does not show the present state of its subject, e.g. the last drawing
// of a lens that now has an error
export interface PictureNote {
  text: string;
  // Whether there is an error. It is false, for example, if the next drawing is only on its way.
  isBad: boolean;
}

// The remark on a figure that still shows the state before an error
export function BeforeError({ why }: { why: string }) {
  return (
    <Remark tone="bad" more={why}>
      before the error
    </Remark>
  );
}
