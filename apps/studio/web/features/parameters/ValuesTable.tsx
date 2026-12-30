// The values of a parameter that has several, e.g. one for each ring, as a table. A line has the
// radius of the ring, or the number of the value, and then the cells: the value, and in a fit its
// limits. The table uses the columns of the grid that holds it.
//
// A long table scrolls, and only the lines near the view are made. Enter goes to the cell below. A
// column of numbers can be pasted (see PasteColumns).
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

// The height of a line (px), as .line in the styles has it; the most lines in view; and the lines
// made above and below the view
const LINE = 24;
const SHOWN = 10;
const BEYOND = 10;

export function ValuesTable({
  size,
  radii,
  cells,
}: {
  size: number;
  // The radii of the rings; null if the values do not belong to rings
  radii: number[] | null;
  // The cells of a line, by the index of the line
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

// The line and the column of a number box in a table, or in the row of a sheet that sets a whole
// column; null for any other box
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

// Lets the user paste a column of numbers on the number boxes in it. On a box of a table, the
// numbers go to this line and the next ones. On a box that sets a whole column (data-line 0), they
// start at the first line.
//
// onPaste: Take the column and its new values, by line; undefined for a value that stays. Return
// the problem of the values, or null.
//
// The problem is shown in a tooltip until the next click or key.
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
    // A single number is pasted into its box by the browser.
    if (!cell || !isColumn(text)) return;
    event.preventDefault();
    // Leaving the box sets the text typed in it. This must come before the paste, not overwrite it.
    (event.target as HTMLInputElement).blur();
    const pasted = pastedValues(text, cell.line, size, radii);
    setProblem('problem' in pasted ? pasted.problem : onPaste(cell.column, pasted.values));
  };
  // The text stays while the tooltip fades out.
  const said = useLast(problem ?? undefined);
  return (
    <ProblemTip text={said ?? null} opened={problem !== null} position="top">
      <div onPaste={paste}>{children}</div>
    </ProblemTip>
  );
}
