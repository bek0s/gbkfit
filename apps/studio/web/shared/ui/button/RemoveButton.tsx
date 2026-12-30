import { CloseButton } from '@mantine/core';
import { clsx } from 'clsx';
import styles from './RemoveButton.module.css';

// A button at the end of a row that removes the row's thing. `faint` is for places where many such
// buttons stand under each other. The tooltip says what is removed.
export function RemoveButton({
  label,
  onClick,
  faint,
  className,
}: {
  label: string;
  onClick: () => void;
  faint?: boolean;
  className?: string;
}) {
  return (
    <CloseButton
      size="sm"
      className={clsx(styles.button, className)}
      title={label}
      aria-label={label}
      data-part="remove"
      data-faint={faint || undefined}
      onClick={onClick}
    />
  );
}

// The × of an item of a list. It is only seen while the pointer is on the item, which must have the
// attribute data-removable. With the keyboard the user presses Delete on the item instead.
export function ItemRemoveButton({
  label,
  onClick,
  className,
}: {
  label: string;
  onClick: () => void;
  className?: string;
}) {
  return (
    <button
      type="button"
      className={clsx(styles.item, className)}
      tabIndex={-1}
      title={label}
      aria-label={label}
      onClick={(event) => {
        event.stopPropagation();
        onClick();
      }}
    >
      ×
    </button>
  );
}
