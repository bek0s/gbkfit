// Rows of a sheet seldom set, under a line that shows and hides them: its
// title, and what of them is set in a few words. Its line is marked by the
// worst of the problems of its rows while they are hidden, and they are
// shown as the counter of the problems leads to one (see fold).
import { useCallback, useState, type ReactNode } from 'react';
import { useSeverityWithin } from '../state/Problems';
import { FoldScope } from './fold';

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
    <div
      className="more-rows"
      data-open={open || undefined}
      data-severity={(!open && severity) || undefined}
    >
      <button
        type="button"
        className="more-head"
        aria-expanded={open}
        title={about}
        onClick={() => setOpen(!open)}
      >
        <svg className="sh-chev" viewBox="0 0 16 16" aria-hidden="true">
          <path d="M6 4l4 4-4 4" />
        </svg>
        <b>{title}</b>
        <span>{summary}</span>
      </button>
      <FoldScope id={id} open={show}>
        <div className="more-body" hidden={!open}>
          {children}
        </div>
      </FoldScope>
    </div>
  );
}

// How many options are set, as the summary of the rows that set them
export function countText(count: number): string {
  return count > 0 ? `${count} set` : 'by default';
}
