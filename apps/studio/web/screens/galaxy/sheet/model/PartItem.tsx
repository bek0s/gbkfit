// The items of a section of the model, e.g. the frame and the velocity of a component. An item is a
// line that unfolds to rows.
import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import type { Path } from '@/shared/lib/options';
import { Chevron } from '@/shared/ui/icons/signs';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useFolds } from './folds';
import styles from './PartItem.module.css';

// The key of the section, and the keys of the items that it shows
const PartContext = createContext<{ part: string; items: Set<string> } | null>(null);

export function PartItems({ part, children }: { part: string; children: ReactNode }) {
  const [items] = useState(() => new Set<string>());
  return <PartContext value={{ part, items }}>{children}</PartContext>;
}

function usePart() {
  const part = useContext(PartContext);
  if (part === null) throw new Error('an item is used out of a piece');
  return part;
}

// Returns a function that unfolds an item of the section, e.g. after something was added to it
export function useShowItem(): (item: string) => void {
  const { part } = usePart();
  const folds = useFolds();
  return (item) => folds.setItems(part, [item], true);
}

// An item: its title and a short summary, and unfolded its rows and the buttons that add to it. A
// click with Alt folds or unfolds every item of the section. The line shows the problems of the
// options at `path` and at `other`, e.g. of the traits and of their heights.
export function PartItem({
  id,
  title,
  about,
  keys,
  path,
  other,
  summary,
  values,
  add,
  children,
}: {
  id: string;
  title: string;
  // The tooltip of the title: a description, and the keys of the options in the configuration
  about?: string;
  keys?: string | null;
  path?: Path;
  other?: Path;
  summary: string;
  // The text of the tooltip of the line; the summary if not given
  values?: string;
  add?: ReactNode;
  children: ReactNode;
}) {
  const { part, items } = usePart();
  const folds = useFolds();
  const isOpen = folds.isItemOpen(part, id);
  useEffect(() => {
    items.add(id);
    return () => void items.delete(id);
  }, [items, id]);
  const head = (
    <button
      type="button"
      className={styles.head}
      aria-expanded={isOpen}
      title={[!isOpen && (values || summary), 'Alt: every item'].filter(Boolean).join('\n')}
      onClick={(event) => {
        folds.keep(event.currentTarget);
        folds.setItems(part, event.altKey ? [...items] : [id], !isOpen);
      }}
    >
      <Chevron open={isOpen} />
      <b title={[about, keys].filter(Boolean).join('\n') || undefined}>{title}</b>
      <span className={styles.summary}>{summary}</span>
    </button>
  );
  return (
    <div className={styles.item} data-open={isOpen || undefined}>
      {path ? (
        <ProblemField path={path} catches={other} label={title}>
          {head}
        </ProblemField>
      ) : (
        head
      )}
      {isOpen && (
        <div className={styles.body}>
          {children}
          {add && <Adds>{add}</Adds>}
        </div>
      )}
    </div>
  );
}

// Buttons that add something, side by side
export const Adds = ({ children }: { children: ReactNode }) => (
  <div className={styles.adds}>{children}</div>
);

// One entry of an item with several, e.g. a trait, set apart from the next one. Its remove button
// is in the margin of the sheet, and shows on hover.
export const ItemPart = ({ children }: { children: ReactNode }) => (
  <div className={styles.part}>{children}</div>
);
