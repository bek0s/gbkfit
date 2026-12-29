import type { HTMLAttributes, ReactNode, Ref } from 'react';
import { isOwnClick } from '../hooks/clicks';
import { Chevron } from '../icons/signs';

// A row: what it is (its title, its unit after it, or a menu of its units,
// and a line under it), its box, and what is beside the box (e.g. a
// slider, a pill); what it holds across the row under them. A box of a
// number is as wide as a number; any other takes the room that what is
// beside it leaves. One that opens (onOpen; a chevron before its title
// says so) is opened by a click on it, but on what it holds that takes a
// click (its box, its slider). A row that is a block of its sheet by
// itself (heading) has the title of one.
export function Row({
  title,
  titleProps,
  unit,
  sub,
  box,
  beside,
  heading,
  open,
  onOpen,
  current,
  className,
  ref,
  children,
  ...rest
}: {
  title: ReactNode;
  // (of its title: e.g. what drags its value, a tooltip)
  titleProps?: HTMLAttributes<HTMLElement>;
  unit?: ReactNode;
  sub?: ReactNode;
  box?: ReactNode;
  beside?: ReactNode;
  heading?: boolean;
  open?: boolean;
  onOpen?: () => void;
  // (the row the keys act on, in a list)
  current?: boolean;
  className?: string;
  ref?: Ref<HTMLDivElement>;
  children?: ReactNode;
} & Omit<HTMLAttributes<HTMLDivElement>, 'title' | 'onClick'>) {
  return (
    <div
      role="presentation"
      {...rest}
      ref={ref}
      className={['sh-row', onOpen && 'sh-opens', className].filter(Boolean).join(' ')}
      data-heading={heading || undefined}
      data-open={open || undefined}
      data-current={current || undefined}
      onClick={
        onOpen &&
        ((event) => {
          if (!isOwnClick(event)) onOpen();
        })
      }
    >
      {onOpen && (
        <button
          type="button"
          className="sh-unfold"
          aria-expanded={open ?? false}
          aria-label={open ? 'Fold' : 'Unfold'}
          onClick={onOpen}
        >
          <Chevron open={open} />
        </button>
      )}
      <div className="sh-title">
        <b {...titleProps}>
          {title}
          {unit && <i>{unit}</i>}
        </b>
        {sub && <small>{sub}</small>}
      </div>
      <div className="sh-control" data-part="control">
        {box}
        {beside}
      </div>
      {children}
    </div>
  );
}

// A row that is only read: what it is, and its value as text, from the edge
// of the boxes
export function Fact({
  title,
  about,
  children,
}: {
  title: string;
  about?: string;
  children: ReactNode;
}) {
  return (
    <Row
      className="sh-fact"
      title={title}
      titleProps={{ title: about }}
      box={<span>{children}</span>}
    />
  );
}
