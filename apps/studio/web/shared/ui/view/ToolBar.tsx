// The tools of a picture, in a bar over it. The order is the same everywhere: the tools for every
// view, the tools for the shown view, and at the right end the field of the maps and the actions on
// the picture.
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

// Tools that belong together and stand close to each other
export const ToolGroup = ({ children }: { children: ReactNode }) => (
  <span className={styles.group}>{children}</span>
);

// Words between the tools
export const ToolText = ({ className, children }: { className?: string; children: ReactNode }) => (
  <span className={clsx(styles.text, className)}>{children}</span>
);

// A value among the tools, with its label
export const ToolValue = ({ title, children }: { title?: string; children: ReactNode }) => (
  <label className={styles.text} title={title}>
    {children}
  </label>
);

// A menu among the tools. The button shows `text`, e.g. the current choice. At the right end of the
// bar the menu needs side="end".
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

// The current item of a long series, e.g. a channel, with buttons that step to the previous and the
// next item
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

// The width of the field that the maps show, with buttons to make it wider or narrower and to show
// the whole field. A button without a function is disabled. In a narrow picture only the last
// button stays. With inNarrow="steps" all buttons stay, but not the word "Field".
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
