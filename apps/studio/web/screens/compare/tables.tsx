// The tables of a comparison. The merits of its results, a row each result,
// so that those of a kind are under each other however many results there
// are; under them, a column each result, what differs between their recipes.
// And their best values with their errors, a column each result, marked
// where one differs from the best of them by more than their errors, and
// where one ended at a limit of its range. Export saves each as a file.
import clsx from 'clsx';
import type { CSSProperties, ReactNode } from 'react';
import {
  errorsText,
  EVIDENCE_NOTE,
  evidenceText,
  valueText,
  warningsOf,
} from '@/entities/fit/result';
import { comparedTable } from '@/entities/fit/resultTables';
import {
  apart,
  comparedValues,
  useParamFacts,
  valuesOf,
  type ComparedValue,
} from '@/entities/fit/resultValues';
import { keyName } from '@/entities/parameter/params';
import { BoardBar } from '@/features/board/BoardBar';
import { BoardBody } from '@/features/board/BoardBody';
import type { Cell } from '@/shared/lib/csv';
import { duration, grouped, readable, significant } from '@/shared/lib/format';
import { saveCsv } from '@/shared/lib/save';
import { unitText } from '@/shared/lib/units';
import { Note } from '@/shared/ui/state/Note';
import { Dot } from '@/shared/ui/text/Dot';
import { FigureTitle } from '@/shared/ui/view/FigureTitle';
import { useDifferences } from './recipes';
import {
  aloneOn,
  bestOn,
  bicOf,
  chi2On,
  observationOf,
  type CompareResult,
  type Known,
} from './results';
import styles from './tables.module.css';
import { Warned } from './Warned';

interface TableProps {
  known: Known[];
  datasets: string[];
  // (what the files are named after)
  name: string;
}

// A result, as a table names it: with the datasets it fitted, if the results
// fitted several
function ResultName({ result, several }: { result: CompareResult; several: boolean }) {
  return (
    <>
      <Dot colour={result.colour} />
      {result.short}
      {several && <small>{result.datasets.map(({ name }) => name).join(', ')}</small>}
    </>
  );
}

// A row: what it is of (with its unit; more in its tooltip), and a cell of
// each result; those of a group are together, under its name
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
              <th key={result.run} data-hidden={result.isHidden || undefined} title={result.title}>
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
                    <td key={results[i].run} data-hidden={results[i].isHidden || undefined}>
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
  table: () => Cell[][];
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

// A merit of each result: its number, for a file, and as it is written. One
// that no result has is left out, unless it is known only a while after the
// others: its place is kept, so that nothing moves as it comes.
interface Merit {
  title: string;
  isLate?: boolean;
  about?: string;
  numbers: Cell[];
  text: (number: number, index: number) => ReactNode;
}

export function MeritsTable({ known, datasets, name }: TableProps) {
  const results = known.map((k) => k.result);
  const several = datasets.length > 1;
  const differences = useDifferences(results);
  const merits = meritsOf(known, datasets).filter(
    ({ isLate, numbers }) => isLate || numbers.some((number) => number !== null),
  );
  const warnings = known.map((k) => (k.fit ? warningsOf(k.fit) : null));
  const table = (): Cell[][] => [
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
              <tr key={result.run} data-hidden={result.isHidden || undefined}>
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
  const of = (value: (k: Known) => number | null | undefined): Cell[] =>
    known.map((k) => value(k) ?? null);
  const best = (value: 'chi2' | 'aic' | 'bic' | 'nresiduals') =>
    of((k) => k.fit?.solutions[0]?.[value]);
  // (of a joint fit, of all of its data)
  const ofAll = known.some((k) => k.result.datasets.length > 1)
    ? 'Of all the data that a result fitted'
    : undefined;
  const behind = (k: Known) => {
    const best = bestOn(known, aloneOn(k.result));
    const bic = bicOf(k);
    return best === null || bic === null ? null : bic - bicOf(best)!;
  };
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
      about: several
        ? 'From the best of the results that fitted the same dataset alone'
        : 'From the best',
      numbers: of(behind),
      text: (value) => (Math.round(value) === 0 ? '0' : `+${grouped(value)}`),
    },
    {
      title: 'ln Z',
      about: EVIDENCE_NOTE,
      numbers: of((k) => k.fit?.evidence?.log_z),
      text: (_, i) => evidenceText(known[i].fit!.evidence!),
    },
    { title: 'Data points', about: ofAll, numbers: best('nresiduals'), text: whole },
    {
      title: 'Free values',
      numbers: of((k) =>
        k.fit?.solutions[0] ? Object.keys(k.fit.solutions[0].free).length : null,
      ),
      text: whole,
    },
    { title: 'Evaluations', numbers: of((k) => k.fit?.nevals), text: whole },
    { title: 'Time', numbers: of((k) => k.fit?.time), text: duration },
  ];
}

// ---------------------------------------------------------------------------
// The values

export function ValuesTable({ known, datasets, name }: TableProps) {
  const facts = useParamFacts(known.map((k) => k.best));
  const values = comparedValues(known.map((k, i) => (k.fit ? valuesOf(k.fit, facts[i]) : [])));
  const several = datasets.length > 1;
  // (what the others are compared with: the best of one dataset, else the
  // first that has values)
  const reference =
    (several ? null : bestOn(known, datasets[0] ?? null)) ??
    known.find((k) => k.fit?.solutions[0]) ??
    null;
  // (what makes a quantity, in any of the results; as the sheet of a run)
  const groupOf = ({ name, values: ofResults }: ComparedValue) =>
    facts.map((params) => params.get(keyName(name))?.group).find((group) => group != null) ??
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
      <ValueCell key={k.result.run} row={row} index={i} known={known} reference={reference} />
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
  if (value.state !== 'free') return <span title={value.state}>{readable(value.value, 4)}</span>;
  const theirs = reference === null ? null : row.values[known.indexOf(reference)];
  const differs =
    theirs !== null && theirs !== value && theirs.state === 'free' && apart(value, theirs);
  return (
    <>
      {value.limit && <span className={styles.limit}>at its {value.limit} </span>}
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
