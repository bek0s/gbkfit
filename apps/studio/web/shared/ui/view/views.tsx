// The picture of a screen beside its sheet, and the bars over it, the
// same on every screen: what can be seen, a tab each (see Tabs; those
// seldom seen under More; at the end the texts, e.g. the header of a
// file), and under them the tools, in one order: those of every view,
// those of the view shown, and at the right end the field of the maps
// (see FieldTool) and what is done with the picture (see ToolMenu).
import { useElementSize } from '@mantine/hooks';
import { useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { Caret } from '../button/buttons';
import { ZoomWholeIcon } from '../icons/icons';
import { DropMenu, type MenuEntry } from '../overlay/overlays';

// (isStale: whether what it draws is of before an error, and dimmed; of a
// part of it alone, data-stale on the element of the part)
export function Picture({
  label,
  className,
  isStale,
  children,
}: {
  label: string;
  className?: string;
  isStale?: boolean;
  children: ReactNode;
}) {
  return (
    <section
      className={['picture', className].filter(Boolean).join(' ')}
      aria-label={label}
      data-stale={isStale || undefined}
    >
      {children}
    </section>
  );
}

// The mark of a picture that stays as it was before an error (why: the
// error, on hover)
export function BeforeError({ why }: { why: string }) {
  return (
    <span className="before-error" title={why}>
      before the error
    </span>
  );
}

export function ViewBar({ children }: { children: ReactNode }) {
  return <div className="view-bar">{children}</div>;
}

export function ToolBar({ children, end }: { children?: ReactNode; end?: ReactNode }) {
  return (
    <div className="tool-bar">
      {children}
      {end && <span className="tool-end">{end}</span>}
    </div>
  );
}

// What a side of the screen shows, one of a few, as tabs in a line, the
// one shown underlined (none, if it is of other tabs); the arrow keys move
// along them. Each keeps the width it has as the one shown, so that none
// moves as another is chosen.
export function Tabs<T extends string>({
  items,
  value,
  onChange,
  label,
}: {
  items: { value: T; label: string; count?: ReactNode; title?: string; disabled?: boolean }[];
  value: T | null;
  onChange: (value: T) => void;
  label: string;
}) {
  const list = useRef<HTMLDivElement>(null);
  const step = (by: number) => {
    const buttons = [...list.current!.querySelectorAll<HTMLButtonElement>('button:not(:disabled)')];
    const next =
      buttons[
        (buttons.indexOf(document.activeElement as HTMLButtonElement) + by + buttons.length) %
          buttons.length
      ];
    next?.focus();
    next?.click();
  };
  const first = items.find((item) => !item.disabled)?.value;
  const inTabOrder = items.some((item) => item.value === value) ? value : first;
  return (
    // oxlint-disable-next-line jsx-a11y/interactive-supports-focus -- its tabs take the focus
    <div
      ref={list}
      className="tabs"
      role="tablist"
      aria-label={label}
      onKeyDown={(event) => {
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
        event.preventDefault();
        step(event.key === 'ArrowRight' ? 1 : -1);
      }}
    >
      {items.map((item) => (
        <button
          key={item.value}
          type="button"
          role="tab"
          className="tab"
          aria-selected={item.value === value}
          tabIndex={item.value === inTabOrder ? 0 : -1}
          title={item.title}
          disabled={item.disabled}
          onClick={() => onChange(item.value)}
        >
          <TabText text={item.label} />
          {item.count !== undefined && <small>{item.count}</small>}
        </button>
      ))}
    </div>
  );
}

const TabText = ({ text }: { text: string }) => (
  <span className="tab-text" data-text={text}>
    {text}
  </span>
);

// A text of a picture (e.g. the header of its file), shown in its place by
// a tab of its own, after those of its views
export interface PictureText {
  key: string;
  title: string;
  content: ReactNode;
}

// A view of a picture: its tab, and what it is
export interface ViewItem<T extends string> {
  value: T;
  label: string;
  title?: string;
  description?: string;
  disabled?: boolean;
}

// The tabs of a picture: its views, those seldom seen (and, in a narrow
// picture, the last of the others, as many as do not fit) under More, and
// its texts, one of all of them shown
export function ViewTabs<T extends string>({
  label,
  items,
  value,
  onChange,
  more = [],
  texts = [],
  text = null,
  onText,
}: {
  label: string;
  items: ViewItem<T>[];
  value: T;
  onChange: (value: T) => void;
  more?: ViewItem<T>[];
  texts?: PictureText[];
  // (the text shown, by its key; null: a view)
  text?: string | null;
  onText?: (key: string) => void;
}) {
  const { ref: bar, width } = useElementSize();
  // (every tab and the menu, drawn unseen, for their widths)
  const all = useRef<HTMLDivElement>(null);
  const [fitting, setFitting] = useState(items.length);
  useLayoutEffect(() => {
    if (!all.current || width === 0) return;
    const gap = parseFloat(getComputedStyle(all.current).columnGap);
    const widths = [...all.current.children].map((tab) => tab.getBoundingClientRect().width + gap);
    const textsWidth = widths.splice(items.length + 1).reduce((sum, each) => sum + each, 0);
    const menu = widths.pop()!;
    const total = widths.reduce((sum, each) => sum + each, 0);
    let count = items.length;
    let used = total + textsWidth + (more.length > 0 ? menu : 0);
    if (used > width) {
      used = total + textsWidth + menu;
      while (count > 1 && used > width) used -= widths[--count];
    }
    setFitting(count);
  }, [width, items, more.length, texts.length]);
  const shown = text === null ? value : null;
  const rest = [...items.slice(fitting), ...more];
  return (
    <ViewBar>
      <div className="view-tabs" ref={bar}>
        {items.length > 0 && (
          <Tabs items={items.slice(0, fitting)} value={shown} onChange={onChange} label={label} />
        )}
        {rest.length > 0 && (
          <MoreTab
            label={`More of ${label.charAt(0).toLowerCase()}${label.slice(1)}`}
            entries={rest.map(({ value: each, label: name, title, description, disabled }) => ({
              label: name,
              description: description ?? title,
              disabled,
              current: each === shown,
              onClick: () => onChange(each),
            }))}
          />
        )}
        {texts.length > 0 && (
          <Tabs
            items={texts.map(({ key, title }) => ({ value: key, label: title }))}
            value={text}
            onChange={(key) => onText?.(key)}
            label="Its texts"
          />
        )}
        <div className="view-tabs-all" ref={all} aria-hidden="true">
          {[...items.map((item) => item.label), 'More ⌄', ...texts.map(({ title }) => title)].map(
            (name) => (
              <span key={name} className="tab">
                <TabText text={name} />
              </span>
            ),
          )}
        </div>
      </div>
    </ViewBar>
  );
}

// The views seldom seen, a menu at the end of the tabs: named by the one
// shown, if it is one of them
function MoreTab({ label, entries }: { label: string; entries: MenuEntry[] }) {
  const shown = entries.find((entry) => 'current' in entry && entry.current);
  return (
    <DropMenu
      label={label}
      width={320}
      entries={entries}
      target={
        <button type="button" className="tab" aria-pressed={shown !== undefined} title={label}>
          <TabText text={shown && 'label' in shown ? shown.label : 'More'} />
          <Caret />
        </button>
      }
    />
  );
}

// A button of the tools of an icon, pressed while what it turns on is on;
// its label is its tooltip, unless it has another (e.g. why it is off);
// bad: what it does failed
export function ToolButton({
  label,
  title = label,
  pressed,
  bad,
  disabled,
  onClick,
  children,
}: {
  label: string;
  title?: string;
  pressed?: boolean;
  bad?: boolean;
  disabled?: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      className="tool-button"
      title={title}
      aria-label={label}
      aria-pressed={pressed}
      data-bad={bad || undefined}
      disabled={disabled}
      onClick={onClick}
    >
      {children}
    </button>
  );
}

// A button of the tools of a word, framed
export function TextTool({
  title,
  onClick,
  children,
}: {
  title?: string;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button type="button" className="tool-text" title={title} onClick={onClick}>
      {children}
    </button>
  );
}

// A button of the tools that opens a menu
export function ToolMenu({
  label,
  text,
  entries,
  width,
}: {
  label: string;
  text: string;
  entries: MenuEntry[];
  width?: number;
}) {
  return (
    <DropMenu
      label={label}
      at="end"
      width={width}
      entries={entries}
      target={
        <button type="button" className="tool-text" title={label}>
          {text}
          <Caret />
        </button>
      }
    />
  );
}

const StepSign = ({ path }: { path: string }) => (
  <svg className="tool-sign" viewBox="0 0 16 16" aria-hidden="true">
    <path d={path} />
  </svg>
);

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
    <span className="stepper">
      <ToolButton label={before} disabled={!onBefore} onClick={() => onBefore?.()}>
        <StepSign path="M10 4L6 8l4 4" />
      </ToolButton>
      <span className="stepper-text">{text}</span>
      <ToolButton label={after} disabled={!onAfter} onClick={() => onAfter?.()}>
        <StepSign path="M6 4l4 4-4 4" />
      </ToolButton>
    </span>
  );
}

// The field that the maps show: how wide it is, what makes it wider and
// narrower, and what shows all of it (each off if it does nothing)
export function FieldTool({
  text,
  whole = 'Show all of the field',
  onWider,
  onNarrower,
  onWhole,
}: {
  text: string;
  whole?: string;
  onWider?: () => void;
  onNarrower?: () => void;
  onWhole?: () => void;
}) {
  return (
    <span className="field-tool">
      <span className="field-steps">
        <span className="field-name">Field</span>
        <ToolButton label="Zoom out" disabled={!onWider} onClick={() => onWider?.()}>
          <StepSign path="M4.5 8h7" />
        </ToolButton>
        <span className="field-text">{text}</span>
        <ToolButton label="Zoom in" disabled={!onNarrower} onClick={() => onNarrower?.()}>
          <StepSign path="M4.5 8h7M8 4.5v7" />
        </ToolButton>
      </span>
      <ToolButton label={whole} disabled={!onWhole} onClick={() => onWhole?.()}>
        <ZoomWholeIcon />
      </ToolButton>
    </span>
  );
}

// What the lines of a plot are, under it, each of a colour (a CSS colour)
export function PlotKey({ items }: { items: { label: string; colour: string }[] }) {
  return (
    <ul className="plot-key">
      {items.map(({ label, colour }) => (
        <li key={label}>
          <i style={{ background: colour }} />
          {label}
        </li>
      ))}
    </ul>
  );
}
