import { clsx } from 'clsx';
import { useState, type CSSProperties, type ReactNode } from 'react';
import type { Severity } from '@/shared/lib/problems';
import { IconButton } from '../button/IconButton';
import { NameInput } from '../field/NameInput';
import { Chevron, DotsSign } from '../icons/signs';
import type { MenuEntry } from '../overlay/entries';
import { Menu } from '../overlay/Menu';
import { SheetBlock, SheetHead } from './SheetBlock';
import styles from './Piece.module.css';
import { Note } from '../state/Note';

// The colours of the pieces, in turn (tokens): the first colour of a
// theme is of the hue of its accent, which marks what is chosen, free or
// to act on; it comes last, so that a piece of that colour is rare
const PIECE_COLOURS = ['cat2', 'cat3', 'cat4', 'cat5', 'cat6', 'cat1'];

// The colour of the piece at a place (a token)
export const pieceColour = (i: number) => PIECE_COLOURS[i % PIECE_COLOURS.length];

export const Pieces = ({ className, children }: { className?: string; children: ReactNode }) => (
  <div className={clsx(styles.pieces, className)}>{children}</div>
);

// A piece of a model, e.g. a component of a galaxy, or of what a screen is
// about: its head, a line, and while it is open its body. Its colour, a
// token, is that of its dot.
export const Piece = ({ colour, children }: { colour?: string; children: ReactNode }) => (
  <div
    className={styles.piece}
    style={colour === undefined ? undefined : ({ '--piece': `var(--${colour})` } as CSSProperties)}
  >
    {children}
  </div>
);

const stop = (event: { stopPropagation: () => void }) => event.stopPropagation();

// The line of a piece: its chevron, which folds or unfolds it, and only that;
// its dot, or a picture in the place of it; its name, and its type, in words
// or as a box that changes it; folded, what it is in a few words, under its
// name (summary) or in its tooltip (about); a badge at the end of the line of
// its name; its eye, or the room for one, so that nothing moves as it comes
// (null: neither); and its menu, which can rename it, or what else is at its
// end. A click on the line folds or unfolds it, or, of a piece that can be
// selected, selects it; to the keyboard, its name is the button of that.
export function PieceHead({
  kind,
  name,
  type,
  summary,
  about,
  badge,
  badgeTitle,
  picture,
  open,
  foldable = true,
  selected,
  hidden,
  severity,
  onFold,
  onSelect,
  onRename,
  taken,
  eye,
  menu = [],
  menuTitle,
  end,
}: {
  // What it is called, e.g. 'component'
  kind: string;
  name: string;
  type?: ReactNode;
  summary?: ReactNode;
  about?: string;
  badge?: ReactNode;
  badgeTitle?: string;
  picture?: ReactNode;
  open: boolean;
  foldable?: boolean;
  // Undefined: it is not one of those that are selected
  selected?: boolean;
  // Whether it is hidden in the picture of the screen
  hidden?: boolean;
  // The worst of the problems of what it folds away
  severity?: Severity | null;
  onFold: (line: HTMLElement) => void;
  onSelect?: (line: HTMLElement) => void;
  // Taken: the names that it cannot have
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
    ...menu,
  ];
  return (
    <div
      className={styles.head}
      role="presentation"
      data-selected={selected || undefined}
      data-pictured={picture !== undefined || undefined}
      data-hidden={hidden || undefined}
      data-severity={severity ?? undefined}
      onClick={(event) => (onSelect ?? onFold)(event.currentTarget)}
    >
      {foldable && (
        <button
          type="button"
          className={styles.fold}
          aria-expanded={open}
          aria-label={open ? `Fold ${name}` : `Unfold ${name}`}
          title={open ? 'Fold it' : 'Unfold it'}
          onClick={(event) => {
            event.stopPropagation();
            onFold(event.currentTarget.parentElement!);
          }}
        >
          <Chevron open={open} />
        </button>
      )}
      {picture ?? <span className={styles.dot} />}
      <span className={styles.text} title={open ? undefined : about}>
        <span className={styles.line}>
          {renaming ? (
            <Apart>
              <NameInput
                value={name}
                taken={taken}
                onCommit={(to) => {
                  setRenaming(false);
                  onRename?.(to);
                }}
                onCancel={() => setRenaming(false)}
              />
            </Apart>
          ) : (
            // Its click is that of the line
            <button
              type="button"
              className={styles.name}
              aria-pressed={onSelect && selected}
              aria-expanded={onSelect || !foldable ? undefined : open}
            >
              {name}
            </button>
          )}
          <span className={styles.type}>{type}</span>
          <span className={styles.badge} title={badgeTitle}>
            {badge}
          </span>
        </span>
        {!open && summary && <span className={styles.summary}>{summary}</span>}
      </span>
      {eye === undefined ? <span className={styles.room} /> : eye}
      {entries.length > 0 && (
        <Apart>
          <Menu
            label={`The ${kind} ${name}`}
            side="end"
            width={240}
            // Its rename gives the focus to the field of its name
            returnFocus={false}
            entries={entries}
            target={
              <IconButton size="row" title={menuTitle} label="Its actions">
                <DotsSign />
              </IconButton>
            }
          />
        </Apart>
      )}
      {end && <Apart>{end}</Apart>}
    </div>
  );
}

// What on the line of a piece is used by itself, without folding the piece
const Apart = ({ children }: { children: ReactNode }) => (
  <span role="presentation" onClick={stop}>
    {children}
  </span>
);

// What a piece has, under its line: indented to the name of it
export const PieceBody = ({
  pictured,
  hidden,
  children,
}: {
  pictured?: boolean;
  hidden?: boolean;
  children: ReactNode;
}) => (
  <div className={styles.body} data-pictured={pictured || undefined} hidden={hidden}>
    {children}
  </div>
);

// A block of pieces under its head
export const PieceBlock = ({
  title,
  about,
  empty,
  add,
  children,
}: {
  title: string;
  about?: string;
  // Whether it has no pieces
  empty: boolean;
  // What adds one
  add?: ReactNode;
  children: ReactNode;
}) => (
  <SheetBlock>
    <SheetHead about={about} actions={add}>
      {title}
    </SheetHead>
    {empty ? <Note>None</Note> : <Pieces>{children}</Pieces>}
  </SheetBlock>
);
