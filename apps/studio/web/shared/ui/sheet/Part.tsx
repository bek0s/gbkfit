import { clsx } from 'clsx';
import { useState, type CSSProperties, type ReactNode } from 'react';
import type { Severity } from '@/shared/lib/problems';
import { IconButton } from '../button/IconButton';
import { NameInput } from '../field/NameInput';
import { Chevron, DotsSign } from '../icons/signs';
import type { MenuEntry } from '../overlay/entries';
import { Menu } from '../overlay/Menu';
import { PlainSection, SectionHead } from './PlainSection';
import styles from './Part.module.css';
import { Note } from '../state/Note';

export const Parts = ({ className, children }: { className?: string; children: ReactNode }) => (
  <div className={clsx(styles.parts, className)}>{children}</div>
);

// A part of what a screen shows, e.g. a component of a galaxy. It has a head, and a body while it
// is open. `colour` is the token for the colour of its dot.
export const Part = ({ colour, children }: { colour?: string; children: ReactNode }) => (
  <div
    className={styles.part}
    style={colour === undefined ? undefined : ({ '--part': `var(--${colour})` } as CSSProperties)}
  >
    {children}
  </div>
);

const stop = (event: { stopPropagation: () => void }) => event.stopPropagation();

// The line at the top of a part. From left to right it has:
// - the arrow that folds and unfolds the part
// - the dot, or a picture in its place
// - the name, and the type as a text or as a box that changes it
// - a badge
// - the eye that hides the part in the picture. `null` leaves no space for an eye, and without a
// value the space stays free.
// - the menu, or something else in its place
//
// While the part is folded, a summary is shown under the name, or in the tooltip (`about`). A click
// on the line folds or unfolds the part. A part that can be selected is selected instead. With the
// keyboard the user presses the name to do the same.
export function PartHead({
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
  // What the part is called, e.g. 'component'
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
  // undefined if the part cannot be selected
  selected?: boolean;
  // Whether the part is hidden in the picture
  hidden?: boolean;
  // The worst problem inside the part, shown while the part is folded
  severity?: Severity | null;
  onFold: (line: HTMLElement) => void;
  onSelect?: (line: HTMLElement) => void;
  // `taken` are the names that the part cannot have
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
            // A click on the button also counts as a click on the line, so it needs no handler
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
            // The entry that renames the part gives the focus to the field for the name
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

// Something on the line that is clicked by itself, without folding the part
const Apart = ({ children }: { children: ReactNode }) => (
  <span role="presentation" onClick={stop}>
    {children}
  </span>
);

// The body of a part, indented to line up with the name
export const PartBody = ({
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

// A section of parts with a head
export const PartsSection = ({
  title,
  about,
  empty,
  add,
  children,
}: {
  title: string;
  about?: string;
  // Whether there are no parts
  empty: boolean;
  // The button that adds a part
  add?: ReactNode;
  children: ReactNode;
}) => (
  <PlainSection>
    <SectionHead about={about} actions={add}>
      {title}
    </SectionHead>
    {empty ? <Note>None</Note> : <Parts>{children}</Parts>}
  </PlainSection>
);
