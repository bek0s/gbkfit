import { useCallback, useState, type ReactNode } from 'react';
import { Chevron } from '../icons/signs';
import { useSeverityWithin } from '../state/ProblemsProvider';
import { FoldScope } from './fold';
import styles from './MoreRows.module.css';

// Rows that are seldom needed, under a line that shows or hides them. The line has a title and a
// summary of the rows that are set. While the rows are hidden, the line shows the worst of their
// problems. They are shown when the user follows a problem to one of them (see fold).
export function MoreRows({
  id,
  title,
  summary,
  about,
  children,
}: {
  id: string;
  title: string;
  summary: string;
  about?: string;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const show = useCallback(() => setOpen(true), []);
  const severity = useSeverityWithin(id);
  return (
    <div>
      <button
        type="button"
        className={styles.head}
        aria-expanded={open}
        title={about}
        data-severity={(!open && severity) || undefined}
        onClick={() => setOpen(!open)}
      >
        <Chevron open={open} />
        <b className={styles.title}>{title}</b>
        <span className={styles.summary}>{summary}</span>
      </button>
      <FoldScope id={id} open={show}>
        <div className={styles.rows} hidden={!open}>
          {children}
        </div>
      </FoldScope>
    </div>
  );
}

// The summary of rows by the number of options that are set
export const countText = (count: number): string => (count > 0 ? `${count} set` : 'by default');
