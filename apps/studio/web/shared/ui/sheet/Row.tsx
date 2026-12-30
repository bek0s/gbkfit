import { clsx } from 'clsx';
import type { ComponentPropsWithRef, HTMLAttributes, ReactNode } from 'react';
import { isOwnClick } from '../hooks/clicks';
import { Chevron } from '../icons/signs';
import styles from './Row.module.css';

interface Label {
  label: ReactNode;
  // The tooltip of the label
  about?: string;
  // The unit, or a menu of units, after the label
  unit?: ReactNode;
  // Shown under the label
  note?: ReactNode;
}

// A row of a sheet: a label and a control. The control is the box of the value, and can have more
// beside it, e.g. a slider. The box of a number has a fixed width. Any other box takes the space
// that is left. The children are shown under the label and the control, across the whole row. A row
// with a `disclosure` opens on a click, unless the click is on a control. A `heading` is a row that
// is a section of the sheet by itself.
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
  // The properties of the label, e.g. the handlers that let the user drag the value
  labelProps?: HTMLAttributes<HTMLElement>;
  control?: ReactNode;
  heading?: boolean;
  disclosure?: { open: boolean; onToggle: () => void };
  // Whether this is the current row of its list, i.e. the one that the keys act on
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

// The label of a row, or of a group of rows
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

// Rows under each other
export const Rows = ({ className, children }: { className?: string; children: ReactNode }) => (
  <div className={clsx(styles.rows, className)}>{children}</div>
);

// Rows that belong to the row above them, indented
export const RowGroup = ({ children }: { children: ReactNode }) => (
  <div className={styles.group}>{children}</div>
);

// Small buttons under the rows, for actions on what the rows show
export const RowActions = ({ children }: { children: ReactNode }) => (
  <div className={styles.actions}>{children}</div>
);

// A heading over some rows
export const RowsCaption = ({ children }: { children: ReactNode }) => (
  <h3 className={styles.caption}>{children}</h3>
);

// A row whose value is only read. The text starts where the boxes of other rows start.
export const Fact = ({
  label,
  about,
  children,
}: {
  label: string;
  about?: string;
  children: ReactNode;
}) => <Row className={styles.fact} label={label} about={about} control={<span>{children}</span>} />;
