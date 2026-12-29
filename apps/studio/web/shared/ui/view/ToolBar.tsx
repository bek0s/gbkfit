// The tools of a picture, in a bar over it, in one order: those of every
// view, those of the view shown, and at the right end the field of the maps
// and what is done with the picture
import clsx from 'clsx';
import type { ReactNode } from 'react';
import { Button } from '../button/Button';
import { IconButton } from '../button/IconButton';
import { ZoomWholeIcon } from '../icons/icons';
import { AfterSign, BeforeSign, Caret, MinusSign, PlusSign } from '../icons/signs';
import type { MenuEntry } from '../overlay/entries';
import { Menu } from '../overlay/Menu';
import styles from './ToolBar.module.css';

export function ToolBar({ children, end }: { children?: ReactNode; end?: ReactNode }) {
  return (
    <div className={styles.bar} data-part="tool-bar">
      {children}
      {end && <span className={styles.end}>{end}</span>}
    </div>
  );
}

// Tools that belong together, close to each other
export const ToolGroup = ({ children }: { children: ReactNode }) => (
  <span className={styles.group}>{children}</span>
);

// Words among the tools
export const ToolText = ({ className, children }: { className?: string; children: ReactNode }) => (
  <span className={clsx(styles.text, className)}>{children}</span>
);

// A value among the tools: its words, and the box they name
export const ToolValue = ({ title, children }: { title?: string; children: ReactNode }) => (
  <label className={styles.text} title={title}>
    {children}
  </label>
);

// A menu of the tools: what it is of, or what is chosen in it, in a button.
// It drops from the right of one at the end of the tools.
export function ToolMenu({
  label,
  text,
  entries,
  side,
  width,
}: {
  label: string;
  text: string;
  entries: MenuEntry[];
  side?: 'start' | 'end';
  width?: number;
}) {
  return (
    <Menu
      label={label}
      side={side}
      width={width}
      entries={entries}
      target={
        <Button kind="framed" title={label}>
          {text}
          <Caret />
        </Button>
      }
    />
  );
}

// One of many in a row (e.g. a channel), with what steps to the one before
// and the one after
export function Stepper({
  text,
  before,
  after,
  onBefore,
  onAfter,
}: {
  text: ReactNode;
  before: string;
  after: string;
  onBefore?: () => void;
  onAfter?: () => void;
}) {
  return (
    <span className={clsx(styles.group, styles.stepper)}>
      <IconButton label={before} disabled={!onBefore} onClick={() => onBefore?.()}>
        <BeforeSign />
      </IconButton>
      <span className={styles.step}>{text}</span>
      <IconButton label={after} disabled={!onAfter} onClick={() => onAfter?.()}>
        <AfterSign />
      </IconButton>
    </span>
  );
}

// The field that the maps show: how wide it is, what makes it wider and
// narrower, and what shows all of it (each off if it does nothing). In a
// narrow picture only the last stays (inNarrow: or all of them, without
// their word).
export function FieldTool({
  text,
  whole = 'Show all of the field',
  inNarrow = 'whole',
  onWider,
  onNarrower,
  onWhole,
}: {
  text: string;
  whole?: string;
  inNarrow?: 'whole' | 'steps';
  onWider?: () => void;
  onNarrower?: () => void;
  onWhole?: () => void;
}) {
  return (
    <span className={styles.group}>
      <span className={clsx(styles.group, styles.steps)} data-in-narrow={inNarrow}>
        <span className={styles.word}>Field</span>
        <IconButton label="Zoom out" disabled={!onWider} onClick={() => onWider?.()}>
          <MinusSign />
        </IconButton>
        <span className={styles.width}>{text}</span>
        <IconButton label="Zoom in" disabled={!onNarrower} onClick={() => onNarrower?.()}>
          <PlusSign />
        </IconButton>
      </span>
      <IconButton label={whole} disabled={!onWhole} onClick={() => onWhole?.()}>
        <ZoomWholeIcon />
      </IconButton>
    </span>
  );
}
