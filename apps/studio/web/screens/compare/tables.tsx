// The tables of a comparison.
//
// The table of the merits has a row for each result, so that the same merits are under each other
// however many results there are. Under it is a table of the differences between the recipes, with
// a column for each result.
//
// The table of the values has the best values with their errors and a column for each result. It
// marks a value that differs from that of the best result by more than their errors, and one that
// ended at a limit of its range.
//
// Export saves each table as a file.
import clsx from 'clsx';
import type { CSSProperties, ReactNode } from 'react';
import { valueGroups } from '@/entities/fit/groups';
import { bicBehind, rankedByBic } from '@/entities/run/merits';
import { errorsText, EVIDENCE_NOTE, evidenceText, valueText } from '@/entities/run/result';
import { warningsOfFit } from '@/entities/run/states';
import { comparedTable } from '@/entities/run/tables';
import { apart, comparedValues, type ComparedValue } from '@/entities/run/values';
import { BoardBar } from '@/features/board/BoardBar';
import { BoardBody } from '@/features/board/BoardBody';
import type { CsvCell } from '@/shared/lib/csv';
import { duration, grouped, significant } from '@/shared/lib/format';
import { saveCsv } from '@/shared/lib/save';
import { unitText } from '@/shared/lib/units';
import { Note } from '@/shared/ui/state/Note';
import { Dot } from '@/shared/ui/text/Dot';
import { FigureTitle } from '@/shared/ui/view/FigureTitle';
import { useDifferences } from './recipes';
import { chi2On, observationOf, type CompareResult, type Known } from './results';
import styles from './tables.module.css';
import { Warned } from './Warned';

interface TableProps {
  known: Known[];
  datasets: string[];
  // The start of the names of the files
  name: string;
}

// The name of a result in a table. It has the datasets of the result if the results fitted several.
function ResultName({ result, several }: { result: CompareResult; several: boolean }) {
  return (
    <>
      <Dot colour={result.colour} />
      {result.short}
      {several && <small>{result.datasets.map(({ name }) => name).join(', ')}</small>}
    </>
  );
}

// A row of a table, with a cell for each result. `title` can have a unit, and `about` is its
// tooltip. The rows of a group are together under its name.
interface Row {
  key: string;
  group?: string;
  title: ReactNode;
  about?: string;
  cells: ReactNode[];
}

function ResultTable({
  title,
  about,
  results,
  rows,
  several,
}: {
  title: string;
  about?: string;
  results: CompareResult[];
  rows: Row[];
  several: boolean;
}) {
  const groups = [...new Set(rows.map((row) => row.group))];
  return (
    <section className={styles.table}>
      <FigureTitle title={title} about={about} />
      <table style={{ '--results': results.length } as CSSProperties}>
        <thead>
          <tr>
            <th aria-label={title} />
            {results.map((result) => (
              <th
                key={result.run.id}
                data-hidden={result.isHidden || undefined}
                title={result.title}
              >
                <ResultName result={result} several={several} />
              </th>
            ))}
          </tr>
        </thead>
        {groups.map((group) => (
          <tbody key={group ?? ''}>
            {group !== undefined && (
              <tr className={styles.group}>
                <th scope="rowgroup">{group}</th>
                <td colSpan={results.length} />
              </tr>
            )}
            {rows
              .filter((row) => row.group === group)
              .map((row) => (
                <tr key={row.key}>
                  <th scope="row" title={row.about}>
                    {row.title}
                  </th>
                  {row.cells.map((cell, i) => (
                    <td key={results[i].run.id} data-hidden={results[i].isHidden || undefined}>
                      {cell}
                    </td>
                  ))}
                </tr>
              ))}
          </tbody>
        ))}
      </table>
    </section>
  );
}

function Tables({
  name,
  table,
  children,
}: {
  name: string;
  table: () => CsvCell[][];
  children: ReactNode;
}) {
  const asTable = () => saveCsv(table(), name);
  return (
    <>
      <BoardBar ofObservation={false} exports={[{ label: 'Table as CSV', onClick: asTable }]} />
      <BoardBody rolls>{() => children}</BoardBody>
    </>
  );
}

// ---------------------------------------------------------------------------
// The merits

// A merit of all results. `numbers` are for the file, `text` writes a number on the page.
//
// A merit that no result has is left out. One that is known later than the others (`isLate`) keeps
// its place, so that nothing moves when it comes.
interface Merit {
  title: string;
  isLate?: boolean;
  about?: string;
  numbers: CsvCell[];
  text: (number: number, index: number) => ReactNode;
}

export function MeritsTable({ known, datasets, name }: TableProps) {
  const results = known.map((k) => k.result);
  const several = datasets.length > 1;
  const differences = useDifferences(known);
  const merits = meritsOf(known, datasets).filter(
    ({ isLate, numbers }) => isLate || numbers.some((number) => number !== null),
  );
  const warnings = known.map((k) => k.fit && warningsOfFit(k.fit));
  const table = (): CsvCell[][] => [
    ['result', ...merits.map(({ title }) => title), 'Ended'],
    ...results.map((result, i) => [
      result.name,
      ...merits.map(({ numbers }) => numbers[i]),
      warnings[i] && (warnings[i].map(({ message }) => message).join('; ') || 'converged'),
    ]),
  ];
  return (
    <Tables name={`${name}-merits`} table={table}>
      <section className={clsx(styles.table, styles.merits)}>
        <FigureTitle title="Merits" />
        <table>
          <thead>
            <tr>
              <th>Result</th>
              {merits.map(({ title, about }) => (
                <th key={title} title={about}>
                  {title}
                </th>
              ))}
              <th>Ended</th>
            </tr>
          </thead>
          <tbody>
            {results.map((result, i) => (
              <tr key={result.run.id} data-hidden={result.isHidden || undefined}>
                <th scope="row" title={result.title}>
                  <ResultName result={result} several={several} />
                </th>
                {merits.map(({ title, numbers, text }) => {
                  const number = numbers[i];
                  return <td key={title}>{typeof number === 'number' ? text(number, i) : '–'}</td>;
                })}
                <td>
                  {warnings[i] === null ? (
                    '–'
                  ) : warnings[i].length ? (
                    <Warned warnings={warnings[i]} />
                  ) : (
                    'converged'
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      {differences.length > 0 && (
        <ResultTable
          title="Recipe differences"
          results={results}
          rows={differences.map(({ title, values }) => ({
            key: title,
            title,
            cells: values.map((value) => value ?? '–'),
          }))}
          several={false}
        />
      )}
    </Tables>
  );
}

function meritsOf(known: Known[], datasets: string[]): Merit[] {
  const several = datasets.length > 1;
  const of = (value: (k: Known) => number | null | undefined): CsvCell[] =>
    known.map((k) => value(k) ?? null);
  const best = (value: 'chi2' | 'aic' | 'bic' | 'npoints') => of((k) => k.fit?.statistics[value]);
  // In a joint fit, these merits are of all of its data
  const ofAll = known.some((k) => k.result.datasets.length > 1)
    ? 'Of all the data that a result fitted'
    : undefined;
  const runs = known.map((k) => k.result.run);
  const whole = (value: number) => grouped(value);
  return [
    ...datasets.map((dataset): Merit => ({
      title: several ? `χ²ᵣ of ${dataset}` : 'χ²ᵣ',
      isLate: true,
      numbers: of((k) =>
        observationOf(k.result, dataset) === undefined ? null : chi2On(k, dataset),
      ),
      text: (value) => significant(value, 4),
    })),
    { title: 'χ²', about: ofAll, numbers: best('chi2'), text: whole },
    { title: 'AIC', about: ofAll, numbers: best('aic'), text: whole },
    { title: 'BIC', about: ofAll, numbers: best('bic'), text: whole },
    {
      title: 'ΔBIC',
      about: several ? 'From the best of the results that fitted the same data' : 'From the best',
      numbers: of((k) => bicBehind(k.result.run, runs)),
      text: (value) => (Math.round(value) === 0 ? '0' : `+${grouped(value)}`),
    },
    {
      title: 'ln Z',
      about: EVIDENCE_NOTE,
      numbers: of((k) => k.fit?.evidence?.log_z),
      text: (_, i) => evidenceText(known[i].fit!.evidence!),
    },
    { title: 'Data points', about: ofAll, numbers: best('npoints'), text: whole },
    {
      title: 'Free values',
      numbers: of((k) => k.fit?.values.filter(({ state }) => state === 'free').length),
      text: whole,
    },
    { title: 'Evaluations', numbers: of((k) => k.fit?.nevals), text: whole },
    { title: 'Time', numbers: of((k) => k.fit?.elapsed), text: duration },
  ];
}

// ---------------------------------------------------------------------------
// The values

export function ComparedValuesTable({ known, datasets, name }: TableProps) {
  const values = comparedValues(known.map((k) => k.fit?.values ?? []));
  const several = datasets.length > 1;
  // The result that the others are compared with. It is the best one if the results can be
  // compared, else the first that has values.
  const best = rankedByBic(known.map((k) => k.result.run)).at(0)?.run;
  const reference = known.find((k) => k.fit && (!best || k.result.run === best)) ?? null;
  const groups = known.flatMap((k) =>
    valueGroups(k.fit?.values ?? [], k.detail?.recipe, undefined),
  );
  // The part of the model that a value belongs to, from any of the results. The sheet of a run has
  // the same groups.
  const groupOf = ({ values: ofResults }: ComparedValue) =>
    groups.find(({ params }) => params.some((value) => ofResults.includes(value)))?.title ??
    (ofResults.some((value) => value?.state === 'derived') ? 'Derived' : 'Parameters');
  const rows = values.map((row): Row => ({
    key: row.key,
    group: groupOf(row),
    title: (
      <>
        {row.title ?? row.name}
        {row.radius !== null && `, ${significant(row.radius, 4)}″`}{' '}
        {row.unit && <small>{unitText(row.unit)}</small>}
      </>
    ),
    about: row.name,
    cells: known.map((k, i) => (
      <ValueCell key={k.result.run.id} row={row} index={i} known={known} reference={reference} />
    )),
  }));
  const table = () =>
    comparedTable(
      values,
      known.map((k) => k.result.name),
    );
  return (
    <Tables name={`${name}-values`} table={table}>
      {rows.length > 0 ? (
        <ResultTable
          title="Best values"
          about={several ? 'positions from the reference position of each dataset' : undefined}
          results={known.map((k) => k.result)}
          rows={rows}
          several={several}
        />
      ) : (
        <Note>{known.some((k) => !k.isRead) ? 'Reading the runs…' : 'No values yet'}</Note>
      )}
    </Tables>
  );
}

// The value of a result in a row, with its errors
function ValueCell({
  row,
  index,
  known,
  reference,
}: {
  row: ComparedValue;
  index: number;
  known: Known[];
  reference: Known | null;
}) {
  const value = row.values[index];
  if (value === null) return '–';
  if (value.state !== 'free') return <span title={value.state}>{valueText(value)}</span>;
  const theirs = reference === null ? null : row.values[known.indexOf(reference)];
  const differs =
    theirs !== null && theirs !== value && theirs.state === 'free' && apart(value, theirs);
  return (
    <>
      {value.at_limit && <span className={styles.limit}>at its {value.at_limit} </span>}
      <span
        className={styles.value}
        data-differs={differs || undefined}
        title={
          differs ? `Differs from ${reference!.result.short} by more than their errors` : undefined
        }
      >
        {valueText(value)}
        <small>{errorsText(value)}</small>
      </span>
    </>
  );
}
