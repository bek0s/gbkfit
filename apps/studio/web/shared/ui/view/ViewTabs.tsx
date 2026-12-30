import { useElementSize } from '@mantine/hooks';
import { useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { Caret } from '../icons/signs';
import type { MenuEntry } from '../overlay/entries';
import { Menu } from '../overlay/Menu';
import tabs from './Tabs.module.css';
import { Tabs, TabText } from './Tabs';
import styles from './ViewTabs.module.css';

// The bar for the tabs, over a picture or a screen
export function ViewBar({ children }: { children: ReactNode }) {
  return <div className={styles.bar}>{children}</div>;
}

// A text that belongs to a picture, e.g. the header of its file. It has a tab after those of the
// views, and is shown in place of the picture.
export interface PictureText {
  key: string;
  title: string;
  content: ReactNode;
}

// A view of a picture, and its tab
export interface ViewItem<T extends string> {
  value: T;
  label: string;
  title?: string;
  description?: string;
  disabled?: boolean;
}

// The tabs of a picture: its views, and then its texts, e.g. the header of a file. Views that are
// seldom needed are in a menu "More". In a narrow picture the last tabs that do not fit are in that
// menu too.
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
  // The key of the shown text; null if a view is shown
  text?: string | null;
  onText?: (key: string) => void;
}) {
  const { ref: bar, width } = useElementSize();
  // All tabs and the menu, drawn invisibly to measure their widths
  const all = useRef<HTMLDivElement>(null);
  const [fitting, setFitting] = useState(items.length);
  const names = [...items.map((item) => item.label), 'More ⌄', ...texts.map(({ title }) => title)];
  const drawn = JSON.stringify(names);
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
  }, [width, drawn, items.length, more.length]);
  const shown = text === null ? value : null;
  const rest = [...items.slice(fitting), ...more];
  return (
    <ViewBar>
      <div className={styles.views} ref={bar}>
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
        <div className={styles.all} ref={all} aria-hidden="true">
          {names.map((name) => (
            <span key={name} className={tabs.tab}>
              <TabText text={name} />
            </span>
          ))}
        </div>
      </div>
    </ViewBar>
  );
}

// The menu "More" at the end of the tabs. If one of its views is shown, the menu has the name of
// that view.
function MoreTab({ label, entries }: { label: string; entries: MenuEntry[] }) {
  const shown = entries.find((entry) => 'current' in entry && entry.current);
  return (
    <Menu
      label={label}
      width={320}
      entries={entries}
      target={
        <button type="button" className={tabs.tab} aria-pressed={shown !== undefined} title={label}>
          <TabText text={shown && 'label' in shown ? shown.label : 'More'} />
          <Caret />
        </button>
      }
    />
  );
}
