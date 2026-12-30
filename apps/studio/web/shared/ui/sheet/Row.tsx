import { clsx } from 'clsx';
import type { ComponentPropsWithRef, HTMLAttributes, ReactNode } from 'react';
import { isOwnClick } from '../hooks/clicks';
import { Chevron } from '../icons/signs';
import styles from './Row.module.css';

interface Label {
  label: ReactNode;
  // What it is, in the tooltip of its label
  about?: string;
  // After its label: its unit, or a menu of its units
  unit?: ReactNode;
  // Under its label
  note?: ReactNode;
}

// A row of a sheet: what it is, and its control, the box of its value and
// what is beside that, e.g. a slider. A number is as wide as numbers are; any
// other box takes the room that what is beside it leaves. What the row holds
// across it, under both, is its children. One with a disclosure opens as it
// is clicked, but on what takes a click of its own, e.g. its box. A heading
// is a row that is a section of its sheet by itself.
export function Row({
  label,
  about,
  labelProps,
  unit,
  note,
  control,
  heading,
  disclosure,
  current,
  className,
  children,
  ...rest
}: Label & {
  // Of the label, e.g. what makes it drag the value
  labelProps?: HTMLAttributes<HTMLElement>;
  control?: ReactNode;
  heading?: boolean;
  disclosure?: { open: boolean; onToggle: () => void };
  // Whether the keys of its list act on it
  current?: boolean;
} & Omit<ComponentPropsWithRef<'div'>, 'onClick'>) {
  return (
    <div
      role="presentation"
      {...rest}
      className={clsx(styles.row, disclosure && styles.opens, className)}
      data-part="row"
      data-heading={heading || undefined}
      data-open={disclosure?.open || undefined}
      data-current={current || undefined}
      onClick={
        disclosure &&
        ((event) => {
          if (!isOwnClick(event)) disclosure.onToggle();
        })
      }
    >
      {disclosure && (
        <button
          type="button"
          className={styles.toggle}
          aria-expanded={disclosure.open}
          aria-label={disclosure.open ? 'Fold' : 'Unfold'}
          onClick={disclosure.onToggle}
        >
          <Chevron open={disclosure.open} />
        </button>
      )}
      <RowLabel label={label} about={about} unit={unit} note={note} {...labelProps} />
      <div className={styles.control} data-part="control">
        {control}
      </div>
      {children}
    </div>
  );
}

// What a row is, or a group of them
export const RowLabel = ({
  label,
  about,
  unit,
  note,
  className,
  ...rest
}: Label & HTMLAttributes<HTMLElement>) => (
  <div className={styles.label}>
    <b title={about} {...rest} className={className}>
      {label}
      {unit && <i className={styles.unit}>{unit}</i>}
    </b>
    {note && <small className={styles.note}>{note}</small>}
  </div>
);

// Rows, one under the other
export const Rows = ({ className, children }: { className?: string; children: ReactNode }) => (
  <div className={clsx(styles.rows, className)}>{children}</div>
);

// The rows of what the row over them holds, set in
export const RowGroup = ({ children }: { children: ReactNode }) => (
  <div className={styles.group}>{children}</div>
);

// What can be done with what some rows are of, under them: small buttons
export const RowActions = ({ children }: { children: ReactNode }) => (
  <div className={styles.actions}>{children}</div>
);

// What some rows are of, over them
export const RowsCaption = ({ children }: { children: ReactNode }) => (
  <h3 className={styles.caption}>{children}</h3>
);

// A row that is only read: its value as text, from the edge of the boxes
export const Fact = ({
  label,
  about,
  children,
}: {
  label: string;
  about?: string;
  children: ReactNode;
}) => <Row className={styles.fact} label={label} about={about} control={<span>{children}</span>} />;
