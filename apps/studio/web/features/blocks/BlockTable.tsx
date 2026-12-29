// A table of the blocks of a folder, the overview of their section (e.g.
// the datasets of a project): the heads of its columns, each sorting it by
// its values, in the order the page remembers; its rows, each a block (see
// BlockRow); and the values each row reports, by column, that the table
// sorts by (see useReportRow): a row reads its block itself, so the table
// knows them only as each row tells it.
import { useMergedRef } from '@mantine/hooks';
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
import { BLOCK_KINDS, type BlockFolder } from '@/entities/project/blockKinds';
import { go } from '@/entities/project/place';
import { inSentence, when } from '@/shared/lib/format';
import { placeText, type Problem } from '@/shared/lib/problems';
import { useRemembered } from '@/shared/lib/remember';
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
import { NameInput, useBlockActions } from './BlockMenu';
import styles from './BlockTable.module.css';

// A column: the key of the value of a row that sorts by it, its title,
// what it sorts by (e.g. 'the area of the beam'), whether its values are
// numbers (set to the right), and whether it sorts down first (e.g. the
// latest first)
export interface Column {
  key: string;
  title: string;
  by: string;
  numeric?: boolean;
  downFirst?: boolean;
}

// The values of a row, by the key of each column
export type RowValues = Record<string, SortValue>;

// The longest name shown whole (characters)
const NAME_CAP = 28;

// What a table gives each of its rows: the name of its block, how the
// keyboard reaches it (see useRowFocus), and what it tells its values to
// (see useReportRow)
export interface TableRow {
  name: string;
  focus: RowFocus;
  onValues: (name: string, row: RowValues | null) => void;
}

export function BlockTable({
  id,
  columns,
  names,
  none,
  children,
}: {
  // What the page remembers its order by (e.g. 'datasets')
  id: string;
  columns: readonly Column[];
  names: readonly string[];
  // What it says with no block to list (e.g. 'No datasets yet')
  none: string;
  children: (row: TableRow) => ReactNode;
}) {
  const [sort, setSort] = useRemembered<Sort>(`${id}:sort`, { column: 'name', down: false });
  const [values, onValues] = useRowValues();
  const sorted = sortedKeys(names, values, sort);
  const focusOf = useRowFocus(sorted);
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
          <Fragment key={name}>{children({ name, focus: focusOf(name), onValues })}</Fragment>
        ))}
      </tbody>
    </ScrolledTable>
  );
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

// A row of a block: a click (or Enter) opens it; its menu, at its end, of
// a right click, or of the menu key, renames, duplicates or deletes it. Its
// name comes first, cut if long (all of it on hover), after its picture, if
// it has one, and before a sign of the worst of its problems (all of them
// on hover); then its cells; at the end, what else is done with it, and
// its menu.
export function BlockRow({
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
  folder: BlockFolder;
  name: string;
  picture?: ReactNode;
  // How the keyboard reaches it (see useRowFocus)
  focus: RowFocus;
  problems: readonly Problem[];
  actions?: ReactNode;
  children: ReactNode;
}) {
  const block = useBlockActions(project, folder, name);
  const what = inSentence(BLOCK_KINDS[folder].one);
  const rowRef = useRef<HTMLTableRowElement>(null);
  const { menu, onContextMenu } = useItemMenu({
    label: `The ${what} ${name}`,
    title: block.title,
    entries: block.entries,
    item: rowRef,
  });
  const worst =
    problems.find((problem) => problem.severity === 'error')?.severity ?? problems[0]?.severity;
  return (
    <OpenRow
      ref={useMergedRef(rowRef, ref)}
      focus={focus}
      onOpen={block.renaming ? null : () => go({ kind: 'block', folder, name })}
      className={styles.row}
      data-renaming={block.renaming || undefined}
      onContextMenu={onContextMenu}
    >
      <td>
        <span className={styles.name}>
          {picture}
          <span className={styles.place}>
            <Cut max={NAME_CAP} title={name} className={styles.text} />
            {block.renaming && (
              <NameInput
                project={project}
                folder={folder}
                name={name}
                onDone={() => block.setRenaming(false)}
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
        {block.dialog}
      </td>
    </OpenRow>
  );
}

// A value that a row has not: none, or not read yet
export function NoValue({ reading = false }: { reading?: boolean }) {
  return <Faint>{reading ? '…' : '–'}</Faint>;
}

// When the file of a block last changed (ISO 8601; null: not known)
export function TimeCell({ time }: { time: string | null }) {
  return <td>{time === null ? <NoValue /> : when(time)}</td>;
}

// (what the column of the time sorts by)
export function timeOf(time: string | null): number | null {
  return time === null ? null : Date.parse(time);
}

// A link in a row to a block of the project it names (not a click on the
// row), as a chip with a sign of a link; its name alone if the project has
// none of that name
export function BlockLink({
  folder,
  name,
  exists,
}: {
  folder: BlockFolder;
  name: string;
  exists: boolean;
}) {
  const kind = inSentence(BLOCK_KINDS[folder].one);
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
      // (not a stop of Tab: the row is)
      tabIndex={-1}
      className={styles.link}
      title={`Shared: open the ${kind} ${name}`}
      onClick={(event) => {
        event.stopPropagation();
        go({ kind: 'block', folder, name });
      }}
    >
      <LinkIcon />
      {name}
    </button>
  );
}

// The problems of a row that the library finds, once it has said them
// (none while it is to say them, or if it cannot)
export function problemsOf(described: {
  data?: Problem[];
  isSuccess: boolean;
  isPlaceholderData: boolean;
}): readonly Problem[] {
  return described.isSuccess && !described.isPlaceholderData
    ? (described.data ?? NO_PROBLEMS)
    : NO_PROBLEMS;
}

const NO_PROBLEMS: readonly Problem[] = [];
