// The table of the pieces of a folder, e.g. all datasets of a project. A click on the head of a
// column sorts the rows, and the browser remembers the order.
//
// Each row reads its own piece. So the table does not know the values of the rows until each row
// reports them (see useReportRow).
import { useInViewport, useMergedRef } from '@mantine/hooks';
import {
  Fragment,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
  type Ref,
} from 'react';
import { PIECE_KINDS, type ScreenFolder } from '@/entities/project/pieceKinds';
import { go } from '@/entities/location/pageLocation';
import { inSentence, when } from '@/shared/lib/format';
import { failureOf, placeText, type Problem } from '@/shared/lib/problems';
import { useRemembered } from '@/shared/lib/remember';
import { useFirst } from '@/shared/lib/useFirst';
import { LinkIcon } from '@/shared/ui/icons/icons';
import { useItemMenu } from '@/shared/ui/overlay/itemMenu';
import { Empty } from '@/shared/ui/state/Empty';
import { ProblemSign } from '@/shared/ui/state/ProblemSign';
import { ProblemTip } from '@/shared/ui/state/ProblemTip';
import { OpenRow, useRowFocus, type RowFocus } from '@/shared/ui/table/OpenRow';
import { SortHead } from '@/shared/ui/table/SortHead';
import { ScrolledTable } from '@/shared/ui/table/Table';
import { sortedKeys, type Sort, type SortValue } from '@/shared/ui/table/sorting';
import { Faint } from '@/shared/ui/text/Faint';
import { Cut } from '@/shared/ui/text/Cut';
import { PieceNameInput, usePieceActions } from './PieceMenu';
import styles from './PieceTable.module.css';

// A column of the table.
//
// key: The key of the value that the column sorts by.
// title: The head of the column.
// by: The name of that value, e.g. 'the area of the beam'.
// numeric: Whether the cells are aligned to the right.
// downFirst: Whether the first click sorts downwards, e.g. the latest first.
// isDescribed: Whether the value comes from the library (see useRowDescribed).
export interface TableColumn {
  key: string;
  title: string;
  by: string;
  numeric?: boolean;
  downFirst?: boolean;
  isDescribed?: boolean;
}

// The values of a row, by the keys of the columns
export type RowValues = Record<string, SortValue>;

// A longer name is cut (characters)
const NAME_CAP = 28;

// What the table gives to a row.
//
// name: The name of its piece.
// focus: The keyboard focus of the row (see useRowFocus).
// isSortedByDescribed: Whether the table is sorted by a value that comes from the library (see
// useRowDescribed).
// onValues: Take the values of the row (see useReportRow).
export interface TableRow {
  name: string;
  focus: RowFocus;
  isSortedByDescribed: boolean;
  onValues: (name: string, row: RowValues | null) => void;
}

export function PieceTable({
  id,
  columns,
  names,
  none,
  children,
}: {
  // The key under which the browser remembers the order, e.g. 'datasets'
  id: string;
  columns: readonly TableColumn[];
  names: readonly string[];
  // The text of an empty table, e.g. 'No datasets yet'
  none: string;
  children: (row: TableRow) => ReactNode;
}) {
  const [sort, setSort] = useRemembered<Sort>(`${id}:sort`, { column: 'name', down: false });
  const [values, onValues] = useRowValues();
  const sorted = sortedKeys(names, values, sort);
  const focusOf = useRowFocus(sorted);
  const isSortedByDescribed = columns.some(
    ({ key, isDescribed }) => isDescribed && key === sort.column,
  );
  if (names.length === 0) return <Empty>{none}</Empty>;
  return (
    <ScrolledTable>
      <thead>
        <tr>
          {columns.map(({ key, title, by, numeric, downFirst }) => (
            <SortHead
              key={key}
              column={key}
              sort={sort}
              onSort={setSort}
              by={by}
              downFirst={downFirst}
              numeric={numeric}
            >
              {title}
            </SortHead>
          ))}
          <th aria-label="Actions" />
        </tr>
      </thead>
      <tbody>
        {sorted.map((name) => (
          <Fragment key={name}>
            {children({ name, focus: focusOf(name), isSortedByDescribed, onValues })}
          </Fragment>
        ))}
      </tbody>
    </ScrolledTable>
  );
}

// Return whether a row asks the library to describe its piece, and the ref for the element of the
// row.
//
// A row asks once it has been in view. If the table is sorted by a value from the library, every
// row asks, because the order needs all values.
export function useRowDescribed({ isSortedByDescribed }: Pick<TableRow, 'isSortedByDescribed'>) {
  const { ref, inViewport } = useInViewport<HTMLTableRowElement>();
  const isSeen = useFirst(inViewport || undefined) ?? false;
  return { ref, isDescribed: isSeen || isSortedByDescribed };
}

// The values of all rows, by the names of their pieces, and the function by which a row reports its
// values. A row that is removed reports null.
function useRowValues(): [
  Record<string, RowValues>,
  (name: string, row: RowValues | null) => void,
] {
  const [values, setValues] = useState<Record<string, RowValues>>({});
  const report = useCallback(
    (name: string, row: RowValues | null) =>
      setValues((all) => {
        if (row !== null) return sameRow(all[name], row) ? all : { ...all, [name]: row };
        const { [name]: _gone, ...others } = all;
        return others;
      }),
    [],
  );
  return [values, report];
}

// Report the values of a row to its table. The report is made before the row is drawn, so that the
// row does not jump to its place.
//
// When the row is removed, its values are removed too.
export function useReportRow(
  name: string,
  row: RowValues,
  report: (name: string, row: RowValues | null) => void,
) {
  useLayoutEffect(() => report(name, row), [name, row, report]);
  useEffect(() => () => report(name, null), [name, report]);
}

const sameRow = (a: RowValues | undefined, b: RowValues) =>
  a !== undefined && Object.keys(b).every((key) => a[key] === b[key]);

// The row of a piece. A click or Enter opens the piece. The menu at the end of the row, which a
// right click opens too, renames, duplicates or deletes it.
//
// The row has an optional picture, the name, a sign with the worst of the problems, the cells, and
// the actions. The tooltips have the whole name and all problems.
export function PieceRow({
  ref,
  project,
  folder,
  name,
  picture,
  focus,
  problems,
  actions,
  children,
}: {
  ref?: Ref<HTMLTableRowElement>;
  project: string;
  folder: ScreenFolder;
  name: string;
  picture?: ReactNode;
  // The keyboard focus of the row (see useRowFocus)
  focus: RowFocus;
  problems: readonly Problem[];
  actions?: ReactNode;
  children: ReactNode;
}) {
  const piece = usePieceActions(project, folder, name);
  const what = inSentence(PIECE_KINDS[folder].one);
  const rowRef = useRef<HTMLTableRowElement>(null);
  const { menu, onContextMenu } = useItemMenu({
    label: `The ${what} ${name}`,
    title: piece.title,
    entries: piece.entries,
    item: rowRef,
  });
  const worst =
    problems.find((problem) => problem.severity === 'error')?.severity ?? problems[0]?.severity;
  return (
    <OpenRow
      ref={useMergedRef(rowRef, ref)}
      focus={focus}
      onOpen={piece.renaming ? null : () => go({ kind: 'piece', folder, name })}
      className={styles.row}
      data-renaming={piece.renaming || undefined}
      onContextMenu={onContextMenu}
    >
      <td>
        <span className={styles.name}>
          {picture}
          <span className={styles.place}>
            <Cut max={NAME_CAP} title={name} className={styles.text} />
            {piece.renaming && (
              <PieceNameInput
                project={project}
                folder={folder}
                name={name}
                onDone={() => piece.setRenaming(false)}
              />
            )}
          </span>
          {worst && (
            <ProblemTip
              text={problems
                .map(({ path, message }) =>
                  [placeText(path, null), message].filter(Boolean).join(': '),
                )
                .join('\n')}
            >
              <span className={styles.sign}>
                <ProblemSign severity={worst} />
              </span>
            </ProblemTip>
          )}
        </span>
      </td>
      {children}
      {/* A click on an action, or in its dialog, must not open the piece. */}
      <td
        onClick={(event) => event.stopPropagation()}
        onContextMenu={(event) => event.stopPropagation()}
      >
        <span className={styles.acts}>
          {actions}
          {menu}
        </span>
        {piece.dialog}
      </td>
    </OpenRow>
  );
}

// Shown in place of a value: '…' while it is read, '–' if there is none
export function NoValue({ reading = false }: { reading?: boolean }) {
  return <Faint>{reading ? '…' : '–'}</Faint>;
}

// The time at which the file of a piece last changed (ISO 8601); null if it is not known
export function TimeCell({ time }: { time: string | null }) {
  return <td>{time === null ? <NoValue /> : when(time)}</td>;
}

// The value that the column of the time sorts by
export function timeOf(time: string | null): number | null {
  return time === null ? null : Date.parse(time);
}

// A link from a row to another piece. If the project does not have this piece, only its name is
// shown.
export function PieceLink({
  folder,
  name,
  exists,
}: {
  folder: ScreenFolder;
  name: string;
  exists: boolean;
}) {
  const kind = inSentence(PIECE_KINDS[folder].one);
  if (!exists) {
    return (
      <span className={styles.link} data-missing title={`The project has no ${kind} ${name}`}>
        <LinkIcon />
        {name}
      </span>
    );
  }
  return (
    <button
      type="button"
      className={styles.link}
      title={`Shared: open the ${kind} ${name}`}
      onClick={(event) => {
        event.stopPropagation();
        go({ kind: 'piece', folder, name });
      }}
    >
      <LinkIcon />
      {name}
    </button>
  );
}

// The problems of the piece of a row: that it cannot be read, or the problems that the library
// finds. `described` is undefined for pieces that the library does not describe.
export function rowProblems(
  piece: { error: Error | null },
  described?: { problems: Problem[] },
): readonly Problem[] {
  return piece.error ? [failureOf(piece.error)] : (described?.problems ?? []);
}
