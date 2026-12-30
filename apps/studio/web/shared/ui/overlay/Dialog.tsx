import { Modal } from '@mantine/core';
import type { ReactNode } from 'react';
import { Button } from '../button/Button';
import { useFocusBack } from '../hooks/useFocusBack';
import styles from './Dialog.module.css';
import { Failure } from '../state/Note';

// A dialog over the page. It is open as long as it is mounted. Escape or a click beside it closes
// it. It keeps the focus while it is open and gives it back at the end. A wide dialog has space for
// more than a question, e.g. for the settings.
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

// A dialog with a form. `action` is the word on its main button, and Enter in a field presses that
// button. `error` says why the action failed. `others` are further actions, and `leave` is the word
// on the button that closes the dialog.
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
  // 'danger' for an action that cannot be undone
  kind?: 'primary' | 'danger';
  // Whether the action is not possible yet, or is running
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

// The buttons at the bottom of a dialog
export const DialogActions = ({ children }: { children: ReactNode }) => (
  <div className={styles.actions}>{children}</div>
);
