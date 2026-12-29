// The items of a piece, e.g. the frame and the velocity of a component: each a line
// that folds and unfolds its rows.
import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import type { Path } from '@/entities/library/schema';
import { Chevron } from '@/shared/ui/icons/signs';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useFolds } from './folds';
import styles from './Item.module.css';

// The piece, and the keys of the items that it shows
const PieceContext = createContext<{ piece: string; items: Set<string> } | null>(null);

export function PieceItems({ piece, children }: { piece: string; children: ReactNode }) {
  const [items] = useState(() => new Set<string>());
  return <PieceContext value={{ piece, items }}>{children}</PieceContext>;
}

function usePiece() {
  const piece = useContext(PieceContext);
  if (piece === null) throw new Error('an item is used out of a piece');
  return piece;
}

// What opens an item of the piece, e.g. as something is added to it
export function useShowItem(): (item: string) => void {
  const { piece } = usePiece();
  const folds = useFolds();
  return (item) => folds.setItems(piece, [item], true);
}

// An item, by its key: its title and what it has in a few words, and unfolded its
// rows, and at their foot what adds to it. With Alt, its line folds or unfolds
// every item of the piece. Its line is the home of the problems of its option, if
// it has one, and of another that is shown in it, e.g. the heights of its traits.
export function Item({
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
  // What it is, and its keys in the configuration, in the tooltip of its title
  about?: string;
  keys?: string | null;
  path?: Path;
  other?: Path;
  summary: string;
  // In the tooltip of its line, in place of its summary
  values?: string;
  add?: ReactNode;
  children: ReactNode;
}) {
  const { piece, items } = usePiece();
  const folds = useFolds();
  const isOpen = folds.isItemOpen(piece, id);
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
        folds.setItems(piece, event.altKey ? [...items] : [id], !isOpen);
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

// What adds to what is over it, one beside the other
export const Adds = ({ children }: { children: ReactNode }) => (
  <div className={styles.adds}>{children}</div>
);

// One of several in an item, e.g. a trait, apart from the next: what removes it is
// in the margin of the sheet, seen while it is pointed at
export const ItemPart = ({ children }: { children: ReactNode }) => (
  <div className={styles.part}>{children}</div>
);
