// The head of a screen, in the bar of the Studio (see Bar), the same on
// every screen: the name of what it shows, with a dot while it has edits
// not saved; the counts of its errors and warnings; undo and redo; Revert
// and Save, or the actions of the screen in their place; and its menu. Why
// something of it failed is said on a line under the bar.
import { useEffect, useRef, type ReactNode } from 'react';
import { RedoIcon, UndoIcon } from '../components/icons';
import { ProblemCounter } from '../components/Problems';
import { BarButton, Button } from '../components/ui/basics';
import { InPlace } from '../components/ui/places';
import { Slash } from './Bar';
import { Notice, UPDATE_FIRST, useOlder } from './Notices';

// The saving of the edits of a screen
export interface Saving {
  dirty: boolean;
  // Of what is as its file has it, how many values its file lacks: a save
  // writes the defaults that the page shows of them
  lacking?: number;
  saving: boolean;
  saveError: Error | null;
  // (fails as saveError says)
  save: () => Promise<void>;
  revert: () => void;
  // (of an editor with a history)
  undo?: () => void;
  redo?: () => void;
  canUndo?: boolean;
  canRedo?: boolean;
}

export function ScreenHead({
  title,
  dirty = false,
  saving,
  error,
  menu,
  children,
}: {
  // The name of what it shows, or its field
  title: ReactNode;
  // Whether it has edits not saved (of a screen that saves in its own way)
  dirty?: boolean;
  // How its edits are saved
  saving?: Saving;
  // Why something of it failed, beside its saving
  error?: string;
  menu?: ReactNode;
  // Its other actions
  children?: ReactNode;
}) {
  const lacking = saving?.lacking ?? 0;
  const failed = saving?.saveError?.message ?? error;
  return (
    <>
      <InPlace name="name">
        <Slash />
        {title}
        {(dirty || (saving?.dirty && lacking === 0)) && (
          <span className="bar-dirty" role="status" title="Not saved" aria-label="Not saved" />
        )}
      </InPlace>
      <InPlace name="actions">
        <ProblemCounter
          warnings={
            lacking > 0
              ? [
                  `${lacking} ${lacking === 1 ? 'value' : 'values'} not in its file: Save writes ${lacking === 1 ? 'it' : 'them'}`,
                ]
              : []
          }
        />
        <span className="bar-divider" />
        {saving && <SaveControls saving={saving} />}
        {children}
        {menu}
      </InPlace>
      {failed !== undefined && (
        <InPlace name="notices">
          <Notice>{failed}</Notice>
        </InPlace>
      )}
    </>
  );
}

// Undo and redo, of an editor with a history; Revert, and Save (also
// Ctrl+S)
function SaveControls({ saving: s }: { saving: Saving }) {
  const older = useOlder();
  const save = () => void s.save().catch(() => undefined);
  // (as the button: once, while a save runs)
  useControlKeys((key) => {
    if (key !== 's') return false;
    if (s.dirty && !s.saving) save();
    return true;
  });
  return (
    <>
      {s.undo && s.redo && (
        <UndoRedo undo={s.undo} redo={s.redo} canUndo={s.canUndo} canRedo={s.canRedo} />
      )}
      <BarButton
        disabled={!s.dirty || (s.lacking ?? 0) > 0}
        title="Back to what is saved"
        onClick={s.revert}
      >
        Revert
      </BarButton>
      <SaveButton
        disabled={!s.dirty || older}
        saving={s.saving}
        title={older ? UPDATE_FIRST : 'Save (Ctrl+S)'}
        onClick={save}
      />
    </>
  );
}

// Save, which says so while it does
export function SaveButton({
  disabled,
  saving,
  title,
  onClick,
}: {
  disabled: boolean;
  saving: boolean;
  title?: string;
  onClick: () => void;
}) {
  return (
    <span className="bar-save">
      <Button kind="primary" full disabled={disabled || saving} title={title} onClick={onClick}>
        {saving ? 'Saving…' : 'Save'}
      </Button>
    </span>
  );
}

// Undo and redo; also Ctrl+Z, and Ctrl+Shift+Z or Ctrl+Y, but in a field
// of text, whose own undo it is
export function UndoRedo({
  undo,
  redo,
  canUndo,
  canRedo,
}: Required<Pick<Saving, 'undo' | 'redo'>> & Pick<Saving, 'canUndo' | 'canRedo'>) {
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
    <div className="bar-history" role="group" aria-label="History">
      <button
        type="button"
        className="bar-button bar-icon"
        onClick={undo}
        disabled={!canUndo}
        title="Undo (Ctrl+Z)"
        aria-label="Undo"
      >
        <UndoIcon />
      </button>
      <button
        type="button"
        className="bar-button bar-icon"
        onClick={redo}
        disabled={!canRedo}
        title="Redo (Ctrl+Shift+Z)"
        aria-label="Redo"
      >
        <RedoIcon />
      </button>
    </div>
  );
}

// Acts on a key pressed with Ctrl (or Cmd), in place of what the browser
// does with it, if it is one of its own (act then says so)
function useControlKeys(act: (key: string, event: KeyboardEvent) => boolean) {
  const latest = useRef(act);
  latest.current = act;
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && latest.current(event.key.toLowerCase(), event))
        event.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
}
