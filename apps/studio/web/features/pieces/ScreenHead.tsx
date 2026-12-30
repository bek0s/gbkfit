// The head of a screen, in the bar of the Studio (see Bar). It is the same on every screen: the
// name of the piece, with a dot while it has unsaved edits; the numbers of errors and warnings;
// undo and redo; Revert and Save, or the actions of the screen; and the menu. A failure is said in
// a line under the bar.
import type { ReactNode } from 'react';
import type { Saving } from '@/features/drafts/useSaving';
import { UPDATE_FIRST, useOlder } from '@/features/projects/OlderProject';
import { Button } from '@/shared/ui/button/Button';
import { IconButton } from '@/shared/ui/button/IconButton';
import { isDialogOpen, useControlKeys } from '@/shared/ui/hooks/keys';
import { RedoIcon, UndoIcon } from '@/shared/ui/icons/icons';
import { InSlot } from '@/shared/ui/slots';
import { Notice } from '@/shared/ui/state/Notice';
import { ProblemCounter } from '@/shared/ui/state/ProblemCounter';
import styles from './ScreenHead.module.css';

export function ScreenHead({
  title,
  dirty = false,
  saving,
  error,
  menu,
  children,
}: {
  // The name of the piece, or the field of its name
  title: ReactNode;
  // Whether there are unsaved edits, for a screen that does not use `saving`
  dirty?: boolean;
  // The state and the actions of the draft
  saving?: Saving;
  // Why an action of the screen failed, apart from the save
  error?: string;
  menu?: ReactNode;
  // Other actions of the screen
  children?: ReactNode;
}) {
  const lacking = saving?.lacking ?? 0;
  const failed = saving?.saveError?.message ?? error;
  return (
    <>
      <InSlot name="name">
        <Slash />
        {title}
        {(dirty || (saving?.dirty && lacking === 0)) && (
          <span className={styles.unsaved} role="status" title="Not saved" aria-label="Not saved" />
        )}
      </InSlot>
      <InSlot name="actions">
        <ProblemCounter
          warnings={
            lacking > 0
              ? [
                  `${lacking} ${lacking === 1 ? 'value' : 'values'} not in its file: Save writes ${lacking === 1 ? 'it' : 'them'}`,
                ]
              : []
          }
        />
        <span className={styles.divider} />
        {saving && <SaveControls saving={saving} />}
        {children}
        {menu}
      </InSlot>
      {failed !== undefined && (
        <InSlot name="notices">
          <Notice>{failed}</Notice>
        </InSlot>
      )}
    </>
  );
}

// The slash between two parts of the path
export function Slash() {
  return (
    <i className={styles.slash} aria-hidden="true">
      /
    </i>
  );
}

// Undo, redo, Revert and Save
function SaveControls({ saving: s }: { saving: Saving }) {
  const older = useOlder();
  return (
    <>
      <UndoRedo undo={s.undo} redo={s.redo} canUndo={s.canUndo} canRedo={s.canRedo} />
      <Button
        kind="bare"
        disabled={!s.dirty || s.lacking > 0}
        title="Back to what is saved"
        onClick={s.revert}
      >
        Revert
      </Button>
      <SaveButton
        disabled={!s.dirty || older}
        saving={s.saving}
        title={older ? UPDATE_FIRST : undefined}
        onClick={() => void s.save().catch(() => undefined)}
      />
    </>
  );
}

// The Save button. Ctrl+S does the same.
export function SaveButton({
  disabled,
  saving,
  title = 'Save (Ctrl+S)',
  onClick,
}: {
  disabled: boolean;
  saving: boolean;
  title?: string;
  onClick: () => void;
}) {
  const isOff = disabled || saving;
  useControlKeys((key) => {
    if (key !== 's') return false;
    if (!isOff && !isDialogOpen()) onClick();
    return true;
  });
  return (
    <span className={styles.save}>
      <Button kind="primary" disabled={isOff} title={title} onClick={onClick}>
        {saving ? 'Saving…' : 'Save'}
      </Button>
    </span>
  );
}

// The buttons of undo and redo. Ctrl+Z, Ctrl+Shift+Z and Ctrl+Y do the same, except in a text
// field, which has an undo of its own.
export function UndoRedo({
  undo,
  redo,
  canUndo,
  canRedo,
}: Pick<Saving, 'undo' | 'redo' | 'canUndo' | 'canRedo'>) {
  useControlKeys((key, event) => {
    const typing =
      event.target instanceof HTMLElement &&
      event.target.closest(
        'input:not([type=radio]):not([type=checkbox]):not([type=range]):not([type=button]), textarea, [contenteditable]:not([contenteditable=false])',
      );
    if (typing || (key !== 'z' && key !== 'y')) return false;
    if (key === 'z' && !event.shiftKey) undo();
    else redo();
    return true;
  });
  return (
    <div className={styles.history} role="group" aria-label="History">
      <IconButton onClick={undo} disabled={!canUndo} title="Undo (Ctrl+Z)" label="Undo">
        <UndoIcon />
      </IconButton>
      <IconButton onClick={redo} disabled={!canRedo} title="Redo (Ctrl+Shift+Z)" label="Redo">
        <RedoIcon />
      </IconButton>
    </div>
  );
}
