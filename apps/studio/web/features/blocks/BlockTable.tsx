// A table of the blocks of a folder, the overview of their section (e.g.
// the datasets of a project): the heads of its columns, each sorting it by
// its values, in the order the page remembers; its rows, each a block (see
// BlockRow); and the values each row reports, by column, that the table
// sorts by (see useReportRow): a row reads its block itself, so the table
// knows them only as each row tells it.
import { Tooltip } from '@mantine/core';
import {
  Fragment,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { kindOf } from '@/entities/project/sections';
import { useStudio } from '@/entities/project/studio';
import { inSentence, when } from '@/shared/lib/format';
import { placeText, problemText, type Problem } from '@/shared/lib/problems';
import { useRemembered } from '@/shared/lib/remember';
import { LinkIcon } from '@/shared/ui/icons/icons';
import { useItemMenu } from '@/shared/ui/overlay/itemMenu';
import { ProblemSign } from '@/shared/ui/state/Problems';
import {
  rowKeys,
  SortHead,
  sortedKeys,
  TablePlace,
  useRowFocus,
  type RowFocus,
  type Sort,
  type SortValue,
} from '@/shared/ui/table/table';
import { Cut } from '@/shared/ui/text/truncate';
import { NameInput, useBlockActions } from './BlockMenu';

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
  if (names.length === 0) return <p className="ov-empty">{none}</p>;
  return (
    <TablePlace>
      <table className="ov-table">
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
                className={numeric ? 'ov-num' : undefined}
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
      </table>
    </TablePlace>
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
  project,
  folder,
  name,
  picture,
  focus,
  problems,
  actions,
  children,
}: {
  project: string;
  folder: string;
  name: string;
  picture?: ReactNode;
  // How the keyboard reaches it (see useRowFocus)
  focus: RowFocus;
  problems: readonly Problem[];
  actions?: ReactNode;
  children: ReactNode;
}) {
  const { go } = useStudio();
  const block = useBlockActions(project, folder, name);
  const what = inSentence(kindOf(folder));
  const rowRef = useRef<HTMLTableRowElement>(null);
  const { menu, onContextMenu } = useItemMenu({
    label: `The ${what} ${name}`,
    title: block.title,
    entries: block.entries,
    item: rowRef,
  });
  const worst =
    problems.find((problem) => problem.severity === 'error')?.severity ?? problems[0]?.severity;
  const open = () => go({ kind: 'block', folder, name });
  return (
    <tr
      ref={rowRef}
      className="ov-row"
      data-renaming={block.renaming || undefined}
      onClick={block.renaming ? undefined : open}
      {...focus}
      {...rowKeys(open)}
      onContextMenu={onContextMenu}
    >
      <td className="ov-name">
        <span className="ov-name-box">
          {picture}
          <span className="ov-name-place">
            <Cut max={NAME_CAP} title={name} className="ov-name-text" />
            {block.renaming && (
              <NameInput
                project={project}
                folder={folder}
                name={name}
                path={block.path}
                onDone={() => block.setRenaming(false)}
              />
            )}
          </span>
          {worst && (
            <Tooltip
              label={problems
                .map(({ path, message }) =>
                  [placeText(path, null), problemText(message)].filter(Boolean).join(': '),
                )
                .join('\n')}
              multiline
              maw={360}
              position="top-start"
              openDelay={120}
              classNames={{ tooltip: 'problem-tip' }}
            >
              <span className="ov-sign">
                <ProblemSign severity={worst} />
              </span>
            </Tooltip>
          )}
        </span>
      </td>
      {children}
      {/* (what is done here, and in its dialog, is not a click on the row) */}
      <td
        className="ov-more"
        onClick={(event) => event.stopPropagation()}
        onContextMenu={(event) => event.stopPropagation()}
      >
        <span className="ov-acts">
          {actions}
          {menu}
        </span>
        {block.dialog}
      </td>
    </tr>
  );
}

// A value that a row has not: none, or not read yet
export function NoValue({ reading = false }: { reading?: boolean }) {
  return <span className="ov-faint">{reading ? '…' : '–'}</span>;
}

// When the file of a block last changed (ISO 8601; null: not known)
export function TimeCell({ time }: { time: string | null }) {
  return <td className="ov-time">{time === null ? <NoValue /> : when(time)}</td>;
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
  folder: string;
  name: string;
  exists: boolean;
}) {
  const { go } = useStudio();
  const kind = inSentence(kindOf(folder));
  if (!exists) {
    return (
      <span className="ov-shared" data-missing title={`The project has no ${kind} ${name}`}>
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
      className="ov-shared"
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
