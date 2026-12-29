import { Modal } from '@mantine/core';
import type { ReactNode } from 'react';
import { Button } from '../button/Button';
import { useFocusBack } from '../hooks/useFocusBack';
import styles from './Dialog.module.css';
import { Failure } from '../state/Note';

// A dialog over the page, shown while it is mounted. Escape, or a click
// beside it, closes it; it keeps the focus while it is open, and gives it
// back as it closes. It is wide for more than a question, e.g. the settings.
export function Dialog({
  title,
  wide,
  onClose,
  children,
}: {
  title: ReactNode;
  wide?: boolean;
  onClose: () => void;
  children: ReactNode;
}) {
  useFocusBack();
  return (
    <Modal
      opened
      onClose={onClose}
      title={title}
      size={wide ? 640 : 'md'}
      yOffset="12vh"
      classNames={{ title: styles.title, body: styles.body }}
      closeButtonProps={{ 'aria-label': 'Close' }}
    >
      {children}
    </Modal>
  );
}

// A dialog that asks: what it says or asks for, why what it does failed, and
// under them what it does (its action, a verb, which the Enter key of its
// fields does too), what else can be done instead, and what leaves it.
export function FormDialog({
  title,
  action,
  kind = 'primary',
  disabled,
  error,
  others,
  leave = 'Cancel',
  onSubmit,
  onClose,
  children,
}: {
  title: ReactNode;
  action: string;
  // Danger, if it cannot be undone
  kind?: 'primary' | 'danger';
  // Whether it cannot be done yet, or is being done
  disabled?: boolean;
  error?: Error | null;
  others?: ReactNode;
  leave?: string;
  onSubmit: () => void;
  onClose: () => void;
  children?: ReactNode;
}) {
  return (
    <Dialog title={title} onClose={onClose}>
      <form
        className={styles.form}
        onSubmit={(event) => {
          event.preventDefault();
          onSubmit();
        }}
      >
        {children}
        {error && <Failure>{error.message}</Failure>}
        <DialogActions>
          <Button onClick={onClose}>{leave}</Button>
          {others}
          <Button kind={kind} type="submit" disabled={disabled}>
            {action}
          </Button>
        </DialogActions>
      </form>
    </Dialog>
  );
}

// The buttons at the foot of a dialog
export const DialogActions = ({ children }: { children: ReactNode }) => (
  <div className={styles.actions}>{children}</div>
);
