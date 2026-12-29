// The values of a run (see RunSheet), by what makes them, in the columns of
// those of a new run: each parameter with its value and its error, and
// where it ended between its limits, beside its start; what is fixed, tied
// or solved says so. Under them, what is derived of them: by the recipe,
// and of the mass of the galaxies. A search finds them by title or name.
import { limitPlace, UNMOVED_NOTE } from '@/entities/fit/limits';
import {
  beamPixelsOf,
  errorsText,
  propertyOf,
  rawErrorOf,
  startOf,
  unmovedOf,
  valueText,
  type FitResult,
} from '@/entities/fit/result';
import type { ResultValue } from '@/entities/fit/resultValues';
import type { FitRun } from '@/entities/fit/run';
import { symbolOf, type MassScale } from '@/entities/galaxy/massScales';
import { Finder } from '@/features/parameters/ParamList';
import type { SetupObserved } from '@/shared/api/queries';
import { readable, significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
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
  const result = run.isRunning ? null : run.result;
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const isFound = (texts: (string | null)[]) =>
    words.every((word) => texts.some((text) => text?.toLowerCase().includes(word)));
  const found = values.filter((value) => isFound([value.title, value.element]));
  const unmoved = result ? unmovedOf(result) : new Set<string>();
  // (those of no group, e.g. of a recipe that the library cannot describe)
  const grouped = new Set(groups.flatMap(({ params }) => params.map(({ name }) => name)));
  const sections = [
    ...groups.map(({ key, title, sub, params }) => ({
      key,
      title,
      sub,
      rows: found.filter((value) => params.some(({ name }) => name === value.param)),
    })),
    {
      key: 'others',
      title: 'Parameters',
      sub: '',
      rows: found.filter((value) => !grouped.has(value.param) && value.state !== 'derived'),
    },
    {
      key: 'derived',
      title: 'Derived',
      sub: '',
      rows: found.filter((value) => value.state === 'derived'),
    },
  ].filter(({ rows }) => rows.length > 0);
  const scales = masses
    .map(({ label, scales: all }) => ({
      label,
      scales: all.filter(
        (scale) => scale.value !== null && isFound([symbolOf(scale), scale.name, label]),
      ),
    }))
    .filter((mass) => mass.scales.length > 0);
  const isSampled = result !== null && result.posterior !== null && result.bootstrap === null;
  const shift =
    placement?.vsys && placement.velocity !== null && result
      ? {
          element: placement.vsys,
          by: placement.velocity - (result.solutions[0]?.elements[placement.vsys] ?? NaN),
        }
      : null;
  if (values.length === 0)
    return (
      <p className="note fit-nothing">
        {run.failed ? (
          <span className="error">{run.failed}</span>
        ) : run.isRunning ? (
          'No values yet'
        ) : run.isReading ? (
          'Reading the run…'
        ) : (
          'No result'
        )}
      </p>
    );
  return (
    <>
      <Finder query={query} onQuery={onQuery} />
      {sections.length + scales.length === 0 && <p className="note fit-nothing">None matches</p>}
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
              <ValueRow
                key={value.element}
                value={value}
                result={result}
                isUnmoved={unmoved.has(value.element)}
                shift={
                  shift?.element === value.element && Math.abs(shift.by) > (value.below ?? 1) / 10
                    ? shift.by
                    : null
                }
              />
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
                <td colSpan={2}>
                  {errorsText({ value: scale.value!, below: scale.below, above: scale.above })}
                </td>
              </tr>
            ))}
          </tbody>
        ))}
      </table>
    </>
  );
}

function ValueRow({
  value,
  result,
  isUnmoved,
  shift,
}: {
  value: ResultValue;
  result: FitResult | null;
  isUnmoved: boolean;
  shift: number | null;
}) {
  const { element, title, radius, unit, state, limit, min, max } = value;
  const name = `${title ?? element}${radius === null ? '' : ` at ${significant(radius, 4)}″`}`;
  const start = result && startOf(result, element);
  const raw = result && rawErrorOf(result, element);
  const isUnconstrained =
    result !== null &&
    value.below === null &&
    result.solutions[0].covariance?.unconstrained?.includes(element);
  const flags = [
    ...(isUnconstrained
      ? [
          {
            text: 'not constrained',
            about:
              'The data do not constrain it, alone or with others: many values of it fit as well as this one',
          },
        ]
      : []),
    ...(limit !== null
      ? [{ text: `at its ${limit}`, about: undefined }]
      : isUnmoved
        ? [{ text: 'did not move', about: UNMOVED_NOTE }]
        : []),
  ];
  const place = (at: number) => `${limitPlace([min!, max!], at)}%`;
  const setBy =
    state === 'tied' && result
      ? `= ${String(propertyOf(result.params.properties ?? {}, element))}`
      : state === 'solved'
        ? 'from the data'
        : state === 'fixed'
          ? 'fixed'
          : null;
  return (
    <tr data-state={state} data-limit={limit ?? undefined}>
      <td title={`${name}\n${element}`}>
        {name}
        <i>{unitText(unit)}</i>
        {flags.map(({ text, about }) => (
          <small key={text} title={about}>
            {text}
          </small>
        ))}
        {shift !== null && (
          <small
            className="fit-shifted"
            title="The velocity of the model is relativistic; the data count theirs as radio or optical velocities, or from another rest"
          >
            {valueText({ ...value, value: value.value + shift })} on the data's axis
          </small>
        )}
      </td>
      <td
        title={
          result && value.state === 'free' && result.posterior
            ? `${readable(result.solutions[0].free[element], 4)} at the best fit`
            : undefined
        }
      >
        {valueText(value)}
      </td>
      {setBy ? (
        <td colSpan={2} title={setBy}>
          {setBy}
        </td>
      ) : (
        <>
          <td
            title={
              raw
                ? `± ${significant(raw, 2)} if every pixel were independent, and the errors of the data right`
                : undefined
            }
          >
            {errorsText(value)
              .trim()
              .split(/ (?=\+)/)
              .map((error) => (
                <span key={error}>{error}</span>
              ))}
          </td>
          <td>
            {min !== null && max !== null && max > min ? (
              <span
                className="fit-line"
                title={[
                  start !== null && `started at ${readable(start, 4)}`,
                  `between ${readable(min, 4)} and ${readable(max, 4)}`,
                ]
                  .filter(Boolean)
                  .join(', ')}
              >
                {start !== null && <i data-start style={{ left: place(start) }} />}
                <i style={{ left: place(value.value) }} />
              </span>
            ) : (
              state === 'free' && <span className="fit-none">none</span>
            )}
          </td>
        </>
      )}
    </tr>
  );
}

// What the errors of a result are (see estimateOf)
function errorsAre(result: FitResult): string {
  if (result.bootstrap) return `The spread over ${result.bootstrap.nsamples} refits (bootstrap)`;
  if (result.posterior) return 'The range of 68% of the samples';
  const covariance = result.solutions[0]?.covariance;
  if (!covariance) return 'None: the fitter gives none';
  const pixels = beamPixelsOf(result);
  return [
    'Of the covariance',
    covariance.raw_std && pixels >= 2 && `counting the ${Math.round(pixels)} pixels of a beam`,
    covariance.scaled && 'times the square root of χ²ᵣ',
  ]
    .filter(Boolean)
    .join(', ');
}
