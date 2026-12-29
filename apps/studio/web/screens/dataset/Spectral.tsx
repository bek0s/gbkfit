// The spectral axis of a cube, in its sheet: a row for each of its options
// (its type, its unit, the convention of its velocities, and the line that
// is 0 km/s, at the redshift of the galaxy). Each shows what the header
// says, or a field, once the library finds a problem of that option (see
// the server's ArrayProblem) or one is given; a row with a problem is
// marked, and says it on hover (see ui/state/Problems). No rule is the
// page's: the library describes the file again with each option given.
import type { ReactNode } from 'react';
import { keptAxes, keptAxisUnits } from '@/entities/dataset/arrays';
import {
  axisRange,
  catalogueLineOf,
  catalogueRests,
  LINE_UNITS,
  restOf,
  spectrumOf,
  type AxisChoice,
  type Resolved,
  type Spectral,
  type SpectralKind,
} from '@/entities/dataset/dataset';
import { choicesOf, type Defs, type Schema } from '@/entities/library/schema';
import type { ArrayProblem, CatalogueLine } from '@/shared/api/contract';
import { useLineRests, useLineVelocities, useSchema, type Velocity } from '@/shared/api/queries';
import { significant } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { ChoiceBox } from '@/shared/ui/field/fields';
import { NumberField } from '@/shared/ui/field/inputs';
import { ProblemField } from '@/shared/ui/state/Problems';

// The problem of an array at an option (e.g. 'spectral.unit'), if any
function problemAt(problems: ArrayProblem[], option: string): ArrayProblem | null {
  return problems.find((problem) => problem.path.join('.') === option) ?? null;
}

// Whether a cube has anything for the user to say of its spectral axis: a
// problem of it, or an option of it given
export function hasSpectralChoices({ kind, draft, arrays }: Resolved): boolean {
  const data = arrays.cube?.found.data;
  if (kind !== 'cube' || data === undefined) return false;
  const { kind: spectralKind, convention, line, axisUnit } = draft.spectral;
  return (
    data.problems.some((problem) => problem.path[0] === 'spectral') ||
    spectralKind !== null ||
    convention !== null ||
    line.trim() !== '' ||
    axisUnit !== ''
  );
}

export function SpectralFields({
  resolved,
  onChange,
}: {
  resolved: Resolved;
  onChange?: (spectral: Spectral) => void;
}) {
  const { draft, arrays } = resolved;
  const { spectral } = draft;
  const data = arrays.cube?.found.data;
  const spectrum = spectrumOf(data);
  // (the type of the axis in its header, and the kind given, if any)
  const axis = data ? keptAxes(data)[2] : '';
  const kinds = useAxisChoices('kind');
  const conventions = useAxisChoices('convention');
  // (the unit of the line: one of those of the axis, or the one given)
  const listed = spectrum ? LINE_UNITS[spectrum] : [];
  const units =
    spectral.unit === '' || listed.includes(spectral.unit) ? listed : [...listed, spectral.unit];
  const unit = spectral.unit || units[0];
  // (the lines of the catalogue, in the units and the medium of the axis,
  // the one whose rest is typed, and their velocities from it)
  const medium = data?.spectral_medium ?? null;
  const inUnits = useLineRests(spectrum ? units : [], medium);
  const restsIn = (unit: string) => catalogueRests(inUnits[unit] ?? []);
  const rests = restsIn(unit);
  const chosen = catalogueLineOf(rests, spectral.line);
  const line = Number(spectral.line);
  const velocities =
    useLineVelocities(spectrum && line > 0 ? `${spectral.line} ${unit}` : null, medium).data ?? [];
  if (data === undefined) return null;
  const set = (changed: Partial<Spectral>) => onChange?.({ ...spectral, ...changed });
  // (another unit keeps a line of the catalogue, in that unit)
  const setUnit = (unit: string) => {
    const kept = chosen === null ? undefined : restsIn(unit).find(({ name }) => name === chosen);
    set({ unit, line: kept ? kept.rest : spectral.line });
  };
  const at = (option: string) => problemAt(data.problems, option);
  const [kindProblem, unitProblem, conventionProblem, restProblem] = [
    'spectral.kind',
    'spectral.unit',
    'spectral.convention',
    'spectral.rest',
  ].map(at);
  const rest = restOf(spectral);
  const others = othersNear(rests, velocities, chosen, line);
  const titleIn = (choices: AxisChoice[], given: string | null) =>
    choices.find(({ value }) => value === given)?.title ?? given;
  // (an axis of a known quantity takes its units alone)
  const quantity = data.spectral_quantity ?? null;
  const axisUnits = AXIS_UNITS.filter((group) => quantity === null || group.quantity === quantity);
  return (
    <>
      <Row label="Kind" option="kind">
        {!(kindProblem || spectral.kind) ? (
          axis
        ) : onChange ? (
          // (the line of an axis of another kind is another number)
          <PickOne
            label="What the values of the spectral axis are"
            choices={kinds}
            value={spectral.kind}
            onPick={(kind) =>
              kind !== spectral.kind && set({ kind: kind as SpectralKind, line: '', unit: '' })
            }
          />
        ) : (
          titleIn(kinds, spectral.kind)
        )}
      </Row>
      <Row label="Unit" option="unit">
        {!(unitProblem || spectral.axisUnit) ? (
          unitText(keptAxisUnits(data)[2])
        ) : onChange ? (
          <ChoiceBox
            label="The unit of the spectral axis"
            text={unitText(spectral.axisUnit) || 'Choose'}
            faint={!spectral.axisUnit}
            entries={axisUnits.flatMap(({ title, units }) => [
              ...(quantity === null ? [{ section: title }] : []),
              ...units.map((unit) => ({
                label: unitText(unit),
                description: quantity === null ? undefined : axisRange(data.spectral_values, unit),
                current: unit === spectral.axisUnit,
                onClick: () => set({ axisUnit: unit }),
              })),
            ])}
          />
        ) : (
          unitText(spectral.axisUnit)
        )}
      </Row>
      {(conventionProblem || spectral.convention !== null) && (
        <Row label="Velocities" option="convention">
          {onChange ? (
            <PickOne
              label="The convention of the velocities"
              choices={conventions}
              value={spectral.convention}
              onPick={(convention) => set({ convention: convention as Velocity })}
            />
          ) : (
            titleIn(conventions, spectral.convention)
          )}
        </Row>
      )}
      {(restProblem || spectral.line.trim() !== '') && (
        <>
          <Row
            label="Line"
            option="rest"
            note={
              others.length > 0
                ? `Near: ${others.map(({ name, velocity }) => `${name} ${velocity > 0 ? '+' : '−'}${Math.round(Math.abs(velocity))} km/s`).join(', ')}`
                : undefined
            }
          >
            {onChange ? (
              <ChoiceBox
                label="The line"
                text={chosen ?? (spectral.line.trim() ? 'Other' : 'Choose')}
                faint={chosen === null}
                entries={rests.map(({ name, rest }) => ({
                  label: name,
                  description: `${rest} ${unitText(unit)}`,
                  current: name === chosen,
                  onClick: () => set({ unit, line: rest }),
                }))}
              />
            ) : (
              spectral.line &&
              `${chosen ? `${chosen}, ` : ''}${spectral.line} ${unitText(spectral.unit)}`
            )}
          </Row>
          {onChange && (
            <Row label="Rest">
              <NumberField
                value={spectral.line}
                label={`The rest ${spectrum === 'wavelength' ? 'wavelength' : 'frequency'} of the line`}
                onChange={(line) => set({ line, unit })}
              />
              <span className="sp-unit">
                <PickOne
                  label="The unit of the line"
                  choices={units.map((unit) => ({ value: unit, title: unitText(unit) }))}
                  value={unit}
                  onPick={setUnit}
                />
              </span>
            </Row>
          )}
          {(onChange || spectral.redshift) && (
            <Row label="Redshift">
              {onChange ? (
                <NumberField
                  value={spectral.redshift}
                  placeholder="0"
                  label="The redshift of the galaxy"
                  onChange={(redshift) => set({ redshift })}
                />
              ) : (
                spectral.redshift
              )}
              {/* (the rest that is 0 km/s, at the redshift) */}
              {rest && <span className="sp-result">0 km/s = {restText(rest)}</span>}
            </Row>
          )}
        </>
      )}
    </>
  );
}

// A row of the axis: its label, and its value or field ('–' of none); the
// field of the problems of its option (none: a row of no option); a note
// (e.g. the lines near the one chosen) on hover of its label
function Row({
  label,
  option,
  note,
  children,
}: {
  label: string;
  option?: string;
  note?: string;
  children: ReactNode;
}) {
  const body = (
    <>
      <span className="ds-row-label" title={note}>
        {label}
      </span>
      <div className="sp-value">{children || '–'}</div>
    </>
  );
  if (option === undefined) return <div className="sp-row">{body}</div>;
  return (
    <ProblemField
      path={['cube', 'spectral', option]}
      label={option === 'unit' ? 'Spectral unit' : label}
      className="sp-row"
    >
      {body}
    </ProblemField>
  );
}

// One of the choices of an option, in a box
function PickOne({
  label,
  choices,
  value,
  onPick,
}: {
  label: string;
  choices: AxisChoice[];
  value: string | null;
  onPick: (value: string) => void;
}) {
  const chosen = choices.find((choice) => choice.value === value);
  return (
    <ChoiceBox
      label={label}
      text={chosen?.title ?? 'Choose'}
      faint={chosen === undefined}
      entries={choices.map(({ value: each, title }) => ({
        label: title,
        current: each === value,
        onClick: () => onPick(each),
      }))}
    />
  );
}

// The choices of an option of a spectral axis in the library (e.g. its
// kinds, or the conventions of its velocities), each with its title
export function useAxisChoices(option: 'kind' | 'convention'): AxisChoice[] {
  const defs = useSchema().data?.$defs as Defs | undefined;
  const node = (defs?.SpectralAxis?.properties as Record<string, Schema> | undefined)?.[option];
  const choices =
    ((node?.anyOf ?? []) as Schema[]).map(choicesOf).find((found) => found !== null) ?? [];
  return choices.map(({ value, title }) => ({ value: String(value), title }));
}

// The units a spectral axis can be given, by what its values are (those of
// an axis of a known quantity say what it spans in each, see axisRange)
const AXIS_UNITS = [
  { quantity: 'velocity', title: 'Velocities', units: ['km/s', 'm/s'] },
  { quantity: 'wavelength', title: 'Wavelengths', units: LINE_UNITS.wavelength },
  { quantity: 'frequency', title: 'Frequencies', units: LINE_UNITS.frequency },
];

// The lines of the catalogue near the line chosen (within NEAR km/s of it,
// as the velocities of the axis read them: optical of wavelengths, radio
// of frequencies; see useLineVelocities), but it, nearest first
const NEAR = 2500;

function othersNear(
  rests: { name: string; rest: string }[],
  velocities: CatalogueLine[],
  chosen: string | null,
  line: number,
): { name: string; velocity: number }[] {
  const velocityOf = new Map(velocities.map(({ name, velocity }) => [name, velocity]));
  return rests
    .filter(({ name, rest }) => name !== chosen && Number(rest) !== line)
    .flatMap(({ name }) => {
      const velocity = velocityOf.get(name);
      return typeof velocity === 'number' ? [{ name, velocity }] : [];
    })
    .filter(({ velocity }) => Math.abs(velocity) <= NEAR)
    .sort((a, b) => Math.abs(a.velocity) - Math.abs(b.velocity))
    .slice(0, 4);
}

// A rest as said to the user: to 7 digits, in the symbols of its unit
export function restText(rest: string): string {
  const [value, unit] = rest.split(' ');
  return `${significant(Number(value), 7)} ${unitText(unit)}`;
}
