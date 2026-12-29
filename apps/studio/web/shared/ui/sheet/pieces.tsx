// The pieces of the sheets of the screens that edit a model (the pieces
// of a lens; the components and the parts of the mass of a galaxy): a
// block of them under its head (its title, how many, what unfolds and
// folds them all and what adds one; see FoldAll, AddMenu), each a line
// that unfolds into its body (see PieceHead).
import { useState, type ComponentPropsWithRef, type ReactNode } from 'react';
import { DropMenu, type MenuEntry } from '../overlay/overlays';

const stop = (event: { stopPropagation: () => void }) => event.stopPropagation();

// The colours of the pieces, in turn (tokens): the first colour of a
// theme is of the hue of its accent, which marks what is chosen, free or
// to act on; it comes last, so that a piece of that colour is rare
const PIECE_COLOURS = ['cat2', 'cat3', 'cat4', 'cat5', 'cat6', 'cat1'];

// The colour of the piece at a place (a token)
export function pieceColour(i: number): string {
  return PIECE_COLOURS[i % PIECE_COLOURS.length];
}

// The line of a piece: its chevron, which folds or unfolds it, and only
// that (none if it has nothing to unfold); its colour (that of the piece,
// --piece) or another mark (e.g. its picture), name and type (words, or a
// box that changes it); folded, what it is in a few words, under its name
// (summary) or in its tooltip (about), if given; a badge at the end of the
// line of its name, which gives way first when the line is short (then its
// type); its eye (or the room for one, so that nothing moves as it comes;
// null: neither); and its menu, if it has anything in it, which renames it
// (onRename, if it can be renamed; the field of its name in its place) and
// does what else is given, or what else is at its end (e.g. what removes
// it). A click on the line folds or unfolds it, or, of a piece that can be
// selected, selects it (unfolded, if it was folded) or, if it is selected,
// selects it no longer (see onSelect). What folds or selects it is given
// the line.
export function PieceHead({
  kind,
  name,
  type,
  summary,
  about,
  badge,
  badgeTitle,
  mark = <span className="sh-dot" />,
  open,
  foldable = true,
  selected,
  onFold,
  onSelect = onFold,
  onRename,
  taken,
  eye,
  menu,
  menuTitle,
  end,
}: {
  // What it is, for the label of its menu (e.g. 'piece')
  kind: string;
  name: string;
  type?: ReactNode;
  summary?: ReactNode;
  about?: string;
  badge?: ReactNode;
  badgeTitle?: string;
  mark?: ReactNode;
  open: boolean;
  // (whether it has anything to unfold)
  foldable?: boolean;
  // (undefined: it is not one of those that are selected)
  selected?: boolean;
  onFold: (line: HTMLElement) => void;
  onSelect?: (line: HTMLElement) => void;
  // (taken: the names that it cannot have)
  onRename?: (name: string) => void;
  taken?: string[];
  eye?: ReactNode;
  menu?: MenuEntry[];
  menuTitle?: string;
  end?: ReactNode;
}) {
  const [renaming, setRenaming] = useState(false);
  const entries: MenuEntry[] = [
    ...(onRename ? [{ label: 'Rename', onClick: () => setRenaming(true) }] : []),
    ...(menu ?? []),
  ];
  return (
    <div
      className="sh-piece-head"
      role="button"
      tabIndex={0}
      aria-pressed={selected}
      onClick={(event) => (onSelect ?? onFold)(event.currentTarget)}
      onKeyDown={(event) => event.key === 'Enter' && event.currentTarget.click()}
    >
      {foldable ? (
        <button
          type="button"
          className="sh-fold"
          aria-expanded={open}
          aria-label={open ? `Fold ${name}` : `Unfold ${name}`}
          title={open ? 'Fold it' : 'Unfold it'}
          onClick={(event) => {
            event.stopPropagation();
            onFold(event.currentTarget.parentElement!);
          }}
        >
          <svg className="sh-chev" viewBox="0 0 16 16" aria-hidden="true">
            <path d="M6 4l4 4-4 4" />
          </svg>
        </button>
      ) : (
        <span className="sh-fold" aria-hidden="true" />
      )}
      {mark}
      <span className="sh-piece-text" title={open ? undefined : about}>
        <span className="sh-piece-name">
          {renaming ? (
            <span role="presentation" onClick={stop} onKeyDown={stop}>
              <NameText
                value={name}
                taken={taken}
                onCommit={(to) => {
                  setRenaming(false);
                  onRename?.(to);
                }}
                onCancel={() => setRenaming(false)}
              />
            </span>
          ) : (
            <b>{name}</b>
          )}
          <span className="sh-piece-type">{type}</span>
          <span className="sh-badge" title={badgeTitle}>
            {badge}
          </span>
        </span>
        {!open && summary && <span className="sh-sum">{summary}</span>}
      </span>
      {eye === undefined ? <span className="sh-eye-room" /> : eye}
      {entries.length > 0 && (
        <span role="presentation" onClick={stop} onKeyDown={stop}>
          <DropMenu
            label={`The ${kind} ${name}`}
            width={240}
            at="end"
            // (its rename gives the focus to the field of its name)
            returnFocus={false}
            entries={entries}
            target={
              <button type="button" className="sh-icon" title={menuTitle} aria-label="Its actions">
                <svg viewBox="0 0 16 16">
                  <circle cx="3.5" cy="8" r=".9" />
                  <circle cx="8" cy="8" r=".9" />
                  <circle cx="12.5" cy="8" r=".9" />
                </svg>
              </button>
            }
          />
        </span>
      )}
      {end && (
        <span role="presentation" onClick={stop} onKeyDown={stop}>
          {end}
        </span>
      )}
    </div>
  );
}

// The eye of a piece: it hides the piece in the picture, or shows it again
export function EyeButton({
  what,
  isHidden,
  onClick,
}: {
  what: string;
  isHidden: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      className="sh-icon"
      title={isHidden ? 'Show in the picture' : 'Hide in the picture (not saved)'}
      aria-label={`${isHidden ? 'Show' : 'Hide'} ${what} in the picture`}
      onClick={(event) => {
        event.stopPropagation();
        onClick();
      }}
    >
      {isHidden ? (
        <svg viewBox="0 0 16 16">
          <path d="M2 2l12 12" />
          <path d="M6.2 4c.6-.3 1.2-.5 1.8-.5 4 0 6.5 4.5 6.5 4.5s-.7 1.3-2 2.5M4 5.6C2.4 6.8 1.5 8 1.5 8s2.5 4.5 6.5 4.5c.9 0 1.8-.2 2.6-.6" />
        </svg>
      ) : (
        <svg viewBox="0 0 16 16">
          <path d="M1.5 8s2.5-4.5 6.5-4.5 6.5 4.5 6.5 4.5-2.5 4.5-6.5 4.5S1.5 8 1.5 8z" />
          <circle cx="8" cy="8" r="1.8" />
        </svg>
      )}
    </button>
  );
}

// A name, as typed: set as it is entered or left, unless empty (then as
// it was; a name the library refuses is its problem, shown at the piece);
// Escape: as it was
export function NameText({
  value,
  taken = [],
  onCommit,
  onCancel,
}: {
  value: string;
  taken?: string[];
  onCommit: (name: string) => void;
  onCancel: () => void;
}) {
  const [text, setText] = useState<string | null>(null);
  const name = (text ?? value).trim();
  const isTaken = name !== value && taken.includes(name);
  const commit = () => {
    if (name && name !== value && !isTaken) onCommit(name);
    else onCancel();
    setText(null);
  };
  return (
    <input
      className="sh-name"
      value={text ?? value}
      placeholder="name"
      autoFocus
      onChange={(event) => setText(event.currentTarget.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === 'Enter' && !isTaken) event.currentTarget.blur();
        if (event.key === 'Escape') {
          setText(null);
          onCancel();
        }
      }}
      aria-label="Its name"
      aria-invalid={isTaken || undefined}
      title={isTaken ? `${name} is the name of another` : undefined}
      spellCheck={false}
    />
  );
}

// What unfolds every piece of a block, or, once they all are, folds them
// (of a kind, e.g. 'piece'; none of a block of no pieces)
export function FoldAll({
  what,
  canUnfold,
  canFold,
  onUnfold,
  onFold,
}: {
  what: string;
  canUnfold: boolean;
  canFold: boolean;
  onUnfold: () => void;
  onFold: () => void;
}) {
  if (!canUnfold && !canFold) return null;
  const title = `${canUnfold ? 'Unfold' : 'Fold'} every ${what}`;
  return (
    <button
      type="button"
      className="sh-icon"
      title={title}
      aria-label={title}
      onClick={canUnfold ? onUnfold : onFold}
    >
      <svg viewBox="0 0 16 16">
        <path d={canUnfold ? 'M4 6l4-4 4 4M4 10l4 4 4-4' : 'M4 2l4 4 4-4M4 14l4-4 4 4'} />
      </svg>
    </button>
  );
}

// A button that adds something, in words (e.g. '+ Add', '+ Add velocity')
export function AddButton({
  what,
  ...rest
}: { what?: string } & Omit<ComponentPropsWithRef<'button'>, 'type' | 'className' | 'children'>) {
  return (
    <button {...rest} type="button" className="sh-add">
      + Add{what && ` ${what}`}
    </button>
  );
}

// A block of pieces: its name, what adds one at its end, and the pieces
export function PieceBlock({
  title,
  about,
  isEmpty,
  add,
  children,
}: {
  title: string;
  about?: string;
  isEmpty: boolean;
  add?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="sh-block">
      <h3 className="sh-head" title={about}>
        {title}
        {add && <span className="sh-acts">{add}</span>}
      </h3>
      {isEmpty ? <p className="note">None</p> : <div className="sh-pieces">{children}</div>}
    </section>
  );
}

// What adds a piece to a block: a menu of what can be added
export function AddMenu({
  label,
  entries,
  width = 300,
  filters = false,
}: {
  label: string;
  entries: MenuEntry[];
  width?: number;
  filters?: boolean;
}) {
  return (
    <DropMenu
      label={label}
      width={width}
      at="end"
      entries={entries}
      filters={filters}
      target={<AddButton title={label} />}
    />
  );
}

// The entry of such a menu that says why nothing can be added
export const nothingToAdd = (label: string): MenuEntry[] => [
  { label, onClick: () => {}, disabled: true },
];
