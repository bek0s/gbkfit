// The tables of a comparison, a column each result: their merits, with what
// differs between their recipes under them; and their best values with their
// errors, marked where one differs from the best of them by more than their
// errors, and where one ended at a limit of its range. Export saves each as
// a file.
import type { CSSProperties, ReactNode } from 'react';
import { csvText, type Cell } from '../../components/csv';
import { duration, grouped, readable, significant } from '../../components/format';
import { PictureName } from '../../components/MapPanel';
import { save } from '../../components/save';
import { unitText } from '../../components/units';
import { BoardBar, BoardBody } from '../board/parts';
import { errorsText, evidenceText, valueText, warningsOf } from '../fit/result';
import { comparedTable } from '../fit/resultTables';
import { apart, comparedValues, useParamFacts, valuesOf, type ComparedValue } from '../fit/resultValues';
import { EVIDENCE_NOTE } from '../fit/RunStatistics';
import { useDifferences } from './recipes';
import { aloneOn, bestOn, bicOf, chi2On, observationOf, type CompareResult, type Known } from './results';
import { Warned } from './Warned';

interface TableProps {
  known: Known[];
  datasets: string[];
  // (what the files are named after)
  name: string;
}

// A row: what it is of (with its unit; more in its tooltip), and a cell of
// each result
interface Row {
  key: string;
  title: ReactNode;
  about?: string;
  cells: ReactNode[];
}

function ResultTable({ title, about, results, rows, several }: { title: string; about?: string; results: CompareResult[]; rows: Row[]; several: boolean }) {
  return (
    <section className="compare-table">
      <PictureName title={title} about={about} />
      <table style={{ '--results': results.length } as CSSProperties}>
        <thead>
          <tr>
            <th aria-label={title} />
            {results.map((result) => (
              <th key={result.run} data-hidden={result.isHidden || undefined} title={result.title}>
                <i className="board-dot" style={{ background: result.colour }} />
                {result.short}
                {several && <small>{result.datasets.map(({ name }) => name).join(', ')}</small>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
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
      </table>
    </section>
  );
}

function Tables({ name, table, children }: { name: string; table: () => Cell[][]; children: ReactNode }) {
  const asTable = () => save(new Blob([csvText(table())], { type: 'text/csv' }), `${name.replace(/[^\w.-]+/g, '_')}.csv`);
  return (
    <>
      <BoardBar ofObservation={false} more={[{ label: 'Table as CSV', onClick: asTable }]} />
      <BoardBody rolls>{() => children}</BoardBody>
    </>
  );
}

// ---------------------------------------------------------------------------
// The merits

// A merit of each result: its number, for a file, and as it is written
interface Merit {
  title: string;
  about?: string;
  numbers: Cell[];
  text: (number: number, index: number) => ReactNode;
}

export function MeritsTable({ known, datasets, name }: TableProps) {
  const results = known.map((k) => k.result);
  const several = datasets.length > 1;
  const differences = useDifferences(results);
  const merits = meritsOf(known, datasets).filter(({ numbers }) => numbers.some((number) => number !== null));
  const warnings = known.map((k) => (k.fit ? warningsOf(k.fit) : null));
  const rows: Row[] = [
    ...merits.map(({ title, about, numbers, text }) => ({ key: title, title, about, cells: numbers.map((number, i) => (typeof number === 'number' ? text(number, i) : '–')) })),
    { key: 'ended', title: 'Ended', cells: warnings.map((each) => (each === null ? '–' : each.length ? <Warned warnings={each} /> : 'converged')) },
  ];
  const table = (): Cell[][] => [
    ['merit', ...results.map((result) => result.name)],
    ...merits.map(({ title, numbers }) => [title, ...numbers]),
    ['Ended', ...warnings.map((each) => (each === null ? null : each.map(({ message }) => message).join('; ') || 'converged'))],
  ];
  return (
    <Tables name={`${name}-merits`} table={table}>
      <ResultTable title="Merits" results={results} rows={rows} several={several} />
      {differences.length > 0 && <ResultTable title="Recipe differences" results={results} rows={differences.map(({ title, values }) => ({ key: title, title, cells: values.map((value) => value ?? '–') }))} several={false} />}
    </Tables>
  );
}

function meritsOf(known: Known[], datasets: string[]): Merit[] {
  const several = datasets.length > 1;
  const of = (value: (k: Known) => number | null | undefined): Cell[] => known.map((k) => value(k) ?? null);
  const best = (value: 'chi2' | 'aic' | 'bic' | 'nresiduals') => of((k) => k.fit?.solutions[0]?.[value]);
  // (of a joint fit, of all of its data)
  const ofAll = known.some((k) => k.result.datasets.length > 1) ? 'Of all the data that a result fitted' : undefined;
  const behind = (k: Known) => {
    const best = bestOn(known, aloneOn(k.result));
    const bic = bicOf(k);
    return best === null || bic === null ? null : bic - bicOf(best)!;
  };
  const whole = (value: number) => grouped(value);
  return [
    ...datasets.map((dataset): Merit => ({ title: several ? `χ²ᵣ of ${dataset}` : 'χ²ᵣ', numbers: of((k) => (observationOf(k.result, dataset) === undefined ? null : chi2On(k, dataset))), text: (value) => significant(value, 4) })),
    { title: 'χ²', about: ofAll, numbers: best('chi2'), text: whole },
    { title: 'AIC', about: ofAll, numbers: best('aic'), text: whole },
    { title: 'BIC', about: ofAll, numbers: best('bic'), text: whole },
    { title: 'ΔBIC', about: several ? 'From the best of the results that fitted the same dataset alone' : 'From the best', numbers: of(behind), text: (value) => (Math.round(value) === 0 ? '0' : `+${grouped(value)}`) },
    { title: 'ln Z', about: EVIDENCE_NOTE, numbers: of((k) => k.fit?.evidence?.log_z), text: (_, i) => evidenceText(known[i].fit!.evidence!) },
    { title: 'Data points', about: ofAll, numbers: best('nresiduals'), text: whole },
    { title: 'Free values', numbers: of((k) => (k.fit?.solutions[0] ? Object.keys(k.fit.solutions[0].free).length : null)), text: whole },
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
  const reference = (several ? null : bestOn(known, datasets[0] ?? null)) ?? known.find((k) => k.fit?.solutions[0]) ?? null;
  const rows = values.map((row): Row => ({
    key: row.key,
    title: (
      <>
        {row.title ?? row.name}
        {row.radius !== null && `, ${significant(row.radius, 4)}″`} {row.unit && <small>{unitText(row.unit)}</small>}
      </>
    ),
    about: row.name,
    cells: known.map((_, i) => <ValueCell row={row} index={i} known={known} reference={reference} />),
  }));
  const table = () =>
    comparedTable(
      values,
      known.map((k) => k.result.name),
    );
  return (
    <Tables name={`${name}-values`} table={table}>
      {rows.length > 0 ? <ResultTable title="Best values" about={several ? 'positions from the reference position of each dataset' : undefined} results={known.map((k) => k.result)} rows={rows} several={several} /> : <p className="note">{known.some((k) => !k.isRead) ? 'Reading the runs…' : 'No values yet'}</p>}
    </Tables>
  );
}

// The value of a result in a row, with its errors
function ValueCell({ row, index, known, reference }: { row: ComparedValue; index: number; known: Known[]; reference: Known | null }) {
  const value = row.values[index];
  if (value === null) return '–';
  if (value.state !== 'free') return <span title={value.state}>{readable(value.value, 4)}</span>;
  const theirs = reference === null ? null : row.values[known.indexOf(reference)];
  const differs = theirs !== null && theirs !== value && theirs.state === 'free' && apart(value, theirs);
  return (
    <>
      {value.limit && <span className="compare-warned">at its {value.limit} </span>}
      <span className="compare-value" data-differs={differs || undefined} title={differs ? `Differs from ${reference!.result.short} by more than their errors` : undefined}>
        {valueText(value)}
        <small>{errorsText(value)}</small>
      </span>
    </>
  );
}
