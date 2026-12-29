// The values of a run (see RunSheet), by what makes them, in the columns of
// those of a new run: each parameter with its value and its error, and
// where it ended between its limits, beside its start; what is fixed, tied
// or solved says so. Under them, what is derived of them: by the recipe,
// and of the mass of the galaxies. A search finds them by title or name.
import { limitPlace, UNMOVED_NOTE } from '@/entities/fit/limits';
import type { FitRun } from '@/entities/fit/run';
import { symbolOf, type MassScale } from '@/entities/galaxy/massScales';
import { errorsOf, errorsText, valueText } from '@/entities/run/result';
import { endsOf, valueTitle } from '@/entities/run/values';
import { Finder } from '@/features/parameters/Finder';
import type { FitResult, ResultValue } from '@/shared/api/contract';
import type { SetupObserved } from '@/shared/api/queries';
import { readable, significant } from '@/shared/lib/format';
import { searchOf } from '@/shared/lib/search';
import { unitText } from '@/shared/lib/units';
import { Failure, Note } from '@/shared/ui/state/Note';
import { Faint } from '@/shared/ui/text/Faint';
import type { RunResult } from './RunSheet';

// The scales of a component of the mass, and its name
export interface MassValues {
  label: string;
  scales: MassScale[];
}

export function RunValues({
  run,
  result: { groups, values, masses },
  placement,
  query,
  onQuery,
}: {
  run: FitRun;
  result: RunResult;
  placement: SetupObserved['placement'] | null;
  query: string;
  onQuery: (query: string) => void;
}) {
  const { result } = run;
  const isFound = searchOf(query);
  const isDerived = ({ state }: ResultValue) => state === 'derived';
  // Those of no group, e.g. of a recipe that the library cannot set up
  const others = values.filter((value) => !groups.some(({ params }) => params.includes(value)));
  const sections = [
    ...groups,
    {
      key: 'others',
      title: 'Parameters',
      sub: '',
      params: others.filter((value) => !isDerived(value)),
    },
    { key: 'derived', title: 'Derived', sub: '', params: others.filter(isDerived) },
  ]
    .map(({ params, ...section }) => ({
      ...section,
      rows: params.filter(({ title, name }) => isFound(`${title ?? ''} ${name}`)),
    }))
    .filter(({ rows }) => rows.length > 0);
  const scales = masses
    .map(({ label, scales: all }) => ({
      label,
      scales: all.filter(
        (scale) => scale.value !== null && isFound(`${symbolOf(scale)} ${scale.name} ${label}`),
      ),
    }))
    .filter((mass) => mass.scales.length > 0);
  const isSampled = values.some(({ estimate }) => estimate === 'median');
  // How far its velocity is, on the axis of the data, from that of the model
  const shiftOf = ({ name, best_fit: best, error }: ResultValue) => {
    if (name !== placement?.vsys || placement.velocity === null || best === null) return null;
    const shift = placement.velocity - best;
    return Math.abs(shift) > (error?.below ?? 1) / 10 ? shift : null;
  };
  if (values.length === 0)
    return (
      <Note className="fit-nothing">
        {run.failed ? (
          <Failure inline>{run.failed}</Failure>
        ) : run.isRunning ? (
          'No values yet'
        ) : run.isReading ? (
          'Reading the run…'
        ) : (
          'No result'
        )}
      </Note>
    );
  return (
    <>
      <Finder query={query} onQuery={onQuery} />
      {sections.length + scales.length === 0 && <Note className="fit-nothing">None matches</Note>}
      <table className="fit-table fit-values">
        {sections.map(({ key, title, sub, rows }) => (
          <tbody key={key}>
            <tr className="fit-group">
              <th scope="rowgroup">
                <b>{title}</b> {sub}
              </th>
              <th scope="col" title={isSampled ? 'The median of the samples' : undefined}>
                {isSampled ? 'Median' : 'Value'}
              </th>
              <th scope="col" title={result ? errorsAre(result) : undefined}>
                {result && 'Error'}
              </th>
              <th
                scope="col"
                title="Where the value ended between its limits, beside its start (grey)"
              >
                {key !== 'derived' && 'Limits'}
              </th>
            </tr>
            {rows.map((value) => (
              <ValueRow key={value.name} value={value} shift={shiftOf(value)} />
            ))}
          </tbody>
        ))}
        {scales.map(({ label, scales: each }) => (
          <tbody key={label}>
            <tr className="fit-group">
              <th scope="rowgroup" colSpan={4}>
                <b>{label}</b> mass
              </th>
            </tr>
            {each.map((scale) => (
              <tr key={scale.name} title={`${scale.name}, as the derived values of a fit call it`}>
                <td>
                  {symbolOf(scale)}
                  <i>{unitText(scale.unit)}</i>
                </td>
                <td>{significant(scale.value!, 4)}</td>
                <td colSpan={2}>{errorsText({ ...scale, error: endsOf(scale) })}</td>
              </tr>
            ))}
          </tbody>
        ))}
      </table>
    </>
  );
}

function ValueRow({ value: row, shift }: { value: ResultValue; shift: number | null }) {
  const { name, unit, state, tie, value, best_fit: best, error, start, at_limit: limit } = row;
  const title = valueTitle(row);
  const { min, max } = row.limits ?? { min: null, max: null };
  const flags = [
    ...(row.is_constrained
      ? []
      : [
          {
            text: 'not constrained',
            about:
              'The data do not constrain it, alone or with others: many values of it fit as well as this one',
          },
        ]),
    ...(limit !== null
      ? [{ text: `at its ${limit}`, about: undefined }]
      : row.is_unmoved
        ? [{ text: 'did not move', about: UNMOVED_NOTE }]
        : []),
  ];
  const setBy = {
    tied: tie === null ? 'tied' : `= ${tie}`,
    solved: 'from the data',
    fixed: 'fixed',
    free: null,
    derived: null,
  }[state];
  return (
    <tr data-state={state} data-limit={limit ?? undefined}>
      <td title={`${title}\n${name}`}>
        {title}
        <i>{unitText(unit)}</i>
        {flags.map(({ text, about }) => (
          <small key={text} title={about}>
            {text}
          </small>
        ))}
        {shift !== null && value !== null && (
          <small
            className="fit-shifted"
            title="The velocity of the model is relativistic; the data count theirs as radio or optical velocities, or from another rest"
          >
            {valueText({ value: value + shift, error })} on the data's axis
          </small>
        )}
      </td>
      <td
        title={
          row.estimate === 'median' && best !== null
            ? `${readable(best, 4)} at the best fit`
            : undefined
        }
      >
        {valueText(row)}
      </td>
      {setBy ? (
        <td colSpan={2} title={setBy}>
          {setBy}
        </td>
      ) : (
        <>
          <td
            title={
              error?.unscaled
                ? `± ${significant(error.unscaled, 2)} if every pixel were independent, and the errors of the data right`
                : undefined
            }
          >
            {errorsText(row)
              .trim()
              .split(/ (?=\+)/)
              .map((one) => (
                <span key={one}>{one}</span>
              ))}
          </td>
          <td>
            {value !== null && min !== null && max !== null && max > min ? (
              <span
                className="fit-line"
                title={[
                  start !== null && `started at ${readable(start, 4)}`,
                  `between ${readable(min, 4)} and ${readable(max, 4)}`,
                ]
                  .filter(Boolean)
                  .join(', ')}
              >
                {start !== null && (
                  <i data-start style={{ left: `${limitPlace([min, max], start)}%` }} />
                )}
                <i style={{ left: `${limitPlace([min, max], value)}%` }} />
              </span>
            ) : (
              state === 'free' && <Faint>none</Faint>
            )}
          </td>
        </>
      )}
    </tr>
  );
}

// What the errors of a result are
function errorsAre(result: FitResult): string {
  if (result.bootstrap) return `The spread over ${result.bootstrap.nsamples} refits (bootstrap)`;
  const kind = errorsOf(result);
  if (kind === 'posterior') return 'The range of 68% of the samples';
  if (kind === null) return 'None: the fitter gives none';
  const error = result.values.find((value) => value.error)?.error;
  const pixels = result.beam_pixels ?? 0;
  return [
    'Of the covariance',
    error?.counts_beam && pixels >= 2 && `counting the ${Math.round(pixels)} pixels of a beam`,
    error?.is_scaled && 'times the square root of χ²ᵣ',
  ]
    .filter(Boolean)
    .join(', ');
}
