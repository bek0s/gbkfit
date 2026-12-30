// A table of the pieces of a folder, the overview of their section (e.g.
// the datasets of a project): the heads of its columns, each sorting it by
// its values, in the order the page remembers; its rows, each a piece (see
// PieceRow); and the values each row reports, by column, that the table
// sorts by (see useReportRow): a row reads its piece itself, so the table
// knows them only as each row tells it.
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

// A column: the key of the value of a row that sorts by it, its title,
// what it sorts by (e.g. 'the area of the beam'), whether its values are
// numbers (set to the right), whether it sorts down first (e.g. the
// latest first), and whether they are what the library says of the piece
// (see useRowDescribed)
export interface TableColumn {
  key: string;
  title: string;
  by: string;
  numeric?: boolean;
  downFirst?: boolean;
  isDescribed?: boolean;
}

// The values of a row, by the key of each column
export type RowValues = Record<string, SortValue>;

// The longest name shown whole (characters)
const NAME_CAP = 28;

// What a table gives each of its rows: the name of its piece, how the
// keyboard reaches it (see useRowFocus), whether the table is sorted by what
// the library says of each (see useRowDescribed), and what it tells its
// values to (see useReportRow)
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
  // What the page remembers its order by (e.g. 'datasets')
  id: string;
  columns: readonly TableColumn[];
  names: readonly string[];
  // What it says with no piece to list (e.g. 'No datasets yet')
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

// Whether a row asks the library what it says of its piece, and the ref that
// tells it: once it has been in view, or as the table is sorted by it, which
// needs that of every row
export function useRowDescribed({ isSortedByDescribed }: Pick<TableRow, 'isSortedByDescribed'>) {
  const { ref, inViewport } = useInViewport<HTMLTableRowElement>();
  const isSeen = useFirst(inViewport || undefined) ?? false;
  return { ref, isDescribed: isSeen || isSortedByDescribed };
}

// The values of the rows of a table, by the name of each, and how a row
// reports its own (null: a row gone)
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

// A row telling its table its values (before it is drawn: it is in its
// place from the first), and that it is gone as it goes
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

// A row of a piece: a click (or Enter) opens it; its menu, at its end, of
// a right click, or of the menu key, renames, duplicates or deletes it. Its
// name comes first, cut if long (all of it on hover), after its picture, if
// it has one, and before a sign of the worst of its problems (all of them
// on hover); then its cells; at the end, what else is done with it, and
// its menu.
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
  // How the keyboard reaches it (see useRowFocus)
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
      {/* (what is done here, and in its dialog, is not a click on the row) */}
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

// A value that a row has not: none, or not read yet
export function NoValue({ reading = false }: { reading?: boolean }) {
  return <Faint>{reading ? '…' : '–'}</Faint>;
}

// When the file of a piece last changed (ISO 8601; null: not known)
export function TimeCell({ time }: { time: string | null }) {
  return <td>{time === null ? <NoValue /> : when(time)}</td>;
}

// (what the column of the time sorts by)
export function timeOf(time: string | null): number | null {
  return time === null ? null : Date.parse(time);
}

// A link in a row to a piece of the project it names (not a click on the
// row), as a chip with a sign of a link; its name alone if the project has
// none of that name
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

// What is wrong with the piece of a row: that it cannot be read, or what the
// library finds, once it has said it (none: it says nothing of such a piece)
export function rowProblems(
  piece: { error: Error | null },
  described?: { problems: Problem[] },
): readonly Problem[] {
  return piece.error ? [failureOf(piece.error)] : (described?.problems ?? []);
}
