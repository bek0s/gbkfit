import { useCallback, useState, type ReactNode } from 'react';
import { Chevron } from '../icons/signs';
import { useSeverityWithin } from '../state/ProblemsProvider';
import { FoldScope } from './fold';
import styles from './MoreRows.module.css';

// Rows of a sheet seldom set, under a line that shows and hides them: its
// title, and what of them is set in a few words. The line is marked by the
// worst of the problems of its rows while they are hidden, and they are
// shown as the counter of the problems leads to one (see fold).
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

// How many options are set, as the summary of the rows that set them
export const countText = (count: number): string => (count > 0 ? `${count} set` : 'by default');
