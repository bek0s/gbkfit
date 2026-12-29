import { CloseButton } from '@mantine/core';
import { clsx } from 'clsx';
import styles from './RemoveButton.module.css';

// A button that removes what it stands at the end of; faint, where many
// stand under each other. It says what it removes to readers of screens,
// and in its tooltip.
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

// The × of an item of a list, which is marked with data-removable: seen
// while the pointer is on the item. The keyboard has the Delete key of the
// item in its place.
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
