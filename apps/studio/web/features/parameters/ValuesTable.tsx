// The values of a parameter of several (e.g. one per ring) as a table: a
// line for each, what it is (the radius of its ring, or its place) and its
// cells (its value; in a fit, its limits too), on the columns of the grid
// it is in. A long one scrolls, and only the lines in sight are made.
// Enter goes to the cell under one. A column of numbers can be pasted on a
// cell, or on a box that sets a whole column (see PasteColumns).
import {
  useEffect,
  useState,
  type ClipboardEvent,
  type KeyboardEvent,
  type ReactNode,
} from 'react';
import { isColumn, PASTE_NOTE, pastedValues } from '@/entities/parameter/pasted';
import { significant } from '@/shared/lib/format';
import { useLast } from '@/shared/lib/useLast';
import { ProblemTip } from '@/shared/ui/state/ProblemTip';
import styles from './ValuesTable.module.css';

// The height of a line (px; see .line in its styles), the most lines in
// sight, and those made beyond them, on each side
const LINE = 24;
const SHOWN = 10;
const BEYOND = 10;

export function ValuesTable({
  size,
  radii,
  cells,
}: {
  size: number;
  // The radii of the rings that the values are of (null: not of rings)
  radii: number[] | null;
  // The cells of a line
  cells: (line: number) => ReactNode;
}) {
  const [top, setTop] = useState(0);
  const first = Math.max(0, Math.floor(top / LINE) - BEYOND);
  const last = Math.min(size, Math.floor(top / LINE) + SHOWN + BEYOND);
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const cell = event.key === 'Enter' ? cellOf(event.target) : null;
    const under =
      cell &&
      event.currentTarget.querySelector(`[data-line="${cell.line + 1}"]`)?.children[
        cell.column + 1
      ];
    if (!(under instanceof HTMLInputElement)) return;
    event.stopPropagation();
    under.focus();
  };
  return (
    <div
      role="presentation"
      className={styles.table}
      data-own-click
      style={{ maxHeight: SHOWN * LINE }}
      title={PASTE_NOTE}
      onScroll={(event) => setTop(event.currentTarget.scrollTop)}
      onKeyDown={onKeyDown}
    >
      {first > 0 && <div style={{ height: first * LINE }} />}
      {Array.from({ length: last - first }, (_, i) => first + i).map((line) => (
        <div key={line} className={styles.line} data-line={line}>
          <span className={styles.place}>
            {radii ? `${significant(radii[line], 4)}″` : line + 1}
          </span>
          {cells(line)}
        </div>
      ))}
      {last < size && <div style={{ height: (size - last) * LINE }} />}
    </div>
  );
}

// The cell of a number box: its line (see data-line), and its place among
// the cells, after what the line is; null of a box that is of no line. The
// box of a row of a sheet (see Row), of the line that the row is.
function cellOf(target: EventTarget): { line: number; column: number } | null {
  const line = target instanceof HTMLInputElement ? target.parentElement : null;
  const row = line?.dataset.part === 'control' ? line.parentElement : null;
  if (row?.dataset.line !== undefined) return { line: Number(row.dataset.line), column: 0 };
  if (line?.dataset.line === undefined) return null;
  return {
    line: Number(line.dataset.line),
    column: [...line.children].indexOf(target as HTMLInputElement) - 1,
  };
}

// What takes a column of numbers pasted on the boxes in it, those of the
// lines of a table (from the one it is pasted on), or of a line that sets
// all of them (data-line 0: from the first): the values of the elements of
// a column, by its place (undefined: as they are); what it gives is what is
// wrong with them, if anything. What is not taken says why in a tooltip,
// until the next click or key.
export function PasteColumns({
  size,
  radii,
  onPaste,
  children,
}: {
  size: number;
  radii: number[] | null;
  onPaste: (column: number, values: (number | undefined)[]) => string | null;
  children: ReactNode;
}) {
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => {
    if (problem === null) return;
    const hide = () => setProblem(null);
    document.addEventListener('pointerdown', hide, true);
    document.addEventListener('keydown', hide, true);
    return () => {
      document.removeEventListener('pointerdown', hide, true);
      document.removeEventListener('keydown', hide, true);
    };
  }, [problem]);
  const paste = (event: ClipboardEvent<HTMLDivElement>) => {
    const cell = cellOf(event.target);
    const text = event.clipboardData.getData('text');
    // (one number is typed into its box)
    if (!cell || !isColumn(text)) return;
    event.preventDefault();
    // (left first, for what is typed in it not to be set over the paste)
    (event.target as HTMLInputElement).blur();
    const pasted = pastedValues(text, cell.line, size, radii);
    setProblem('problem' in pasted ? pasted.problem : onPaste(cell.column, pasted.values));
  };
  // (as it fades out too)
  const said = useLast(problem ?? undefined);
  return (
    <ProblemTip text={said ?? null} opened={problem !== null} position="top">
      <div onPaste={paste}>{children}</div>
    </ProblemTip>
  );
}
