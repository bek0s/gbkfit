// The section of the spectral axis of a cube. Its options are the kind of the axis, the unit, the
// convention of the velocities, and the line that is 0 km/s, with the redshift of the galaxy.
//
// The user only sets what the header leaves open. An option has a field if the library finds a
// problem with it (see the server's DataArray), or if it is already set. Otherwise the kind and the
// unit are shown as in the header, and the other options are not shown. The library describes the
// file again after each change, so the page has no rules of its own.
import type { ReactNode } from 'react';
import { keptAxes } from '@/entities/dataset/arrays';
import type { Resolved } from '@/entities/dataset/resolved';
import {
  axisRange,
  catalogueLineOf,
  catalogueRests,
  LINE_UNITS,
  restOf,
  spectralQuantityOf,
  type AxisChoice,
  type Spectral,
} from '@/entities/dataset/spectralAxis';
import { useDefs, useLines } from '@/entities/library/queries';
import { choicesOf, type Schema } from '@/entities/library/schema';
import type { DopplerConvention, LineRest, SpectralKind } from '@/shared/api/contract';
import { significant } from '@/shared/lib/format';
import type { Problem } from '@/shared/lib/problems';
import { unitText } from '@/shared/lib/units';
import { NumberField } from '@/shared/ui/field/NumberInput';
import { Select } from '@/shared/ui/field/Select';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { RowName } from './RowName';
import styles from './Spectral.module.css';

// The problem of an array with an option, e.g. 'spectral.unit'; null if there is none
function problemAt(problems: Problem[], option: string): Problem | null {
  return problems.find((problem) => problem.path.join('.') === option) ?? null;
}

// Whether the sheet needs the section of the spectral axis, because the library finds a problem
// with the axis, or because an option is set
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
  onChange?: (changed: Partial<Spectral>) => void;
}) {
  const { draft, arrays } = resolved;
  const { spectral } = draft;
  const data = arrays.cube?.found.data;
  const spectrum = spectralQuantityOf(data);
  const kinds = useAxisChoices('kind');
  const conventions = useAxisChoices('convention');
  // The units for the rest of the line. A unit from a saved dataset can be one that the list does
  // not have.
  const listed = spectrum ? LINE_UNITS[spectrum] : [];
  const units =
    spectral.unit === '' || listed.includes(spectral.unit) ? listed : [...listed, spectral.unit];
  const unit = spectral.unit || units[0];
  // The lines of the catalogue, in the units and the medium of the axis
  const medium = data?.spectral?.medium ?? null;
  const lines = useLines(spectrum ? { units, medium } : null).data ?? [];
  const restsIn = (unit: string) => catalogueRests(lines, unit);
  const rests = restsIn(unit);
  const chosen = catalogueLineOf(rests, spectral.line);
  const line = Number(spectral.line);
  // The lines again, with their velocities relative to the typed rest
  const velocities =
    useLines(spectrum && line > 0 ? { near: `${spectral.line} ${unit}`, medium } : null).data ?? [];
  if (data === undefined) return null;
  // The spectral axis as in the header
  const axis = keptAxes(data).at(2);
  const set = (changed: Partial<Spectral>) => onChange?.(changed);
  // A line of the catalogue stays chosen when the unit changes. Its rest is then given in the new
  // unit.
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
  // If the quantity of the axis is known, the menu has only the units of this quantity
  const quantity = data.spectral?.quantity ?? null;
  const axisUnits = AXIS_UNITS.filter((group) => quantity === null || group.quantity === quantity);
  return (
    <>
      <Row label="Kind" option="kind">
        {!(kindProblem || spectral.kind) ? (
          axis?.ctype
        ) : onChange ? (
          // The rest of the line is cleared, because it depends on the kind of the axis
          <Select
            label="What the values of the spectral axis are"
            options={optionsOf(kinds)}
            value={spectral.kind}
            onChange={(kind) =>
              kind !== spectral.kind && set({ kind: kind as SpectralKind, line: '', unit: '' })
            }
          />
        ) : (
          titleIn(kinds, spectral.kind)
        )}
      </Row>
      <Row label="Unit" option="unit">
        {!(unitProblem || spectral.axisUnit) ? (
          unitText(axis?.cunit)
        ) : onChange ? (
          <Select
            label="The unit of the spectral axis"
            value={spectral.axisUnit || null}
            options={axisUnits.flatMap(({ title, units }) => [
              ...(quantity === null ? [{ section: title }] : []),
              ...units.map((unit) => ({
                value: unit,
                label: unitText(unit),
                description: quantity === null ? undefined : axisRange(data.header_range, unit),
              })),
            ])}
            onChange={(unit) => set({ axisUnit: unit })}
          />
        ) : (
          unitText(spectral.axisUnit)
        )}
      </Row>
      {(conventionProblem || spectral.convention !== null) && (
        <Row label="Velocities" option="convention">
          {onChange ? (
            <Select
              label="The convention of the velocities"
              options={optionsOf(conventions)}
              value={spectral.convention}
              onChange={(convention) => set({ convention: convention as DopplerConvention })}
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
              <Select
                label="The line"
                value={chosen}
                options={rests.map(({ name, rest }) => ({
                  value: name,
                  label: name,
                  description: `${rest} ${unitText(unit)}`,
                }))}
                placeholder={spectral.line.trim() ? 'Other' : 'Choose'}
                onChange={(name) =>
                  set({ unit, line: rests.find((each) => each.name === name)!.rest })
                }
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
              <span className={styles.unit}>
                <Select
                  label="The unit of the line"
                  options={units.map((unit) => ({ value: unit, label: unitText(unit) }))}
                  value={unit}
                  onChange={setUnit}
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
              {/* The rest of the line, shifted by the redshift */}
              {rest && <span className={styles.result}>0 km/s = {restText(rest)}</span>}
            </Row>
          )}
        </>
      )}
    </>
  );
}

// A row of the section, with a label, and a value or a field. A row with an `option` shows the
// problems of the option. The `note` is the tooltip of the label, e.g. the lines near the chosen
// line.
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
      <RowName title={note}>{label}</RowName>
      <div className={styles.value}>{children || '–'}</div>
    </>
  );
  if (option === undefined) return <div className={styles.row}>{body}</div>;
  return (
    <ProblemField
      path={['cube', 'spectral', option]}
      label={option === 'unit' ? 'Spectral unit' : label}
      className={styles.row}
    >
      {body}
    </ProblemField>
  );
}

const optionsOf = (choices: AxisChoice[]) =>
  choices.map(({ value, title }) => ({ value, label: title }));

// The choices for an option of a spectral axis, with their titles, from the schema of the library
export function useAxisChoices(option: 'kind' | 'convention'): AxisChoice[] {
  const defs = useDefs();
  const node = (defs?.SpectralAxis?.properties as Record<string, Schema> | undefined)?.[option];
  const choices =
    ((node?.anyOf ?? []) as Schema[]).map(choicesOf).find((found) => found !== null) ?? [];
  return choices.map(({ value, title }) => ({ value: String(value), title }));
}

// The units that the user can choose for a spectral axis, by the quantity of the axis. If the
// quantity is known, the menu shows the range of the axis in each unit (see axisRange).
const AXIS_UNITS = [
  { quantity: 'velocity', title: 'Velocities', units: ['km/s', 'm/s'] },
  { quantity: 'wavelength', title: 'Wavelengths', units: LINE_UNITS.wavelength },
  { quantity: 'frequency', title: 'Frequencies', units: LINE_UNITS.frequency },
];

// The greatest distance of a line that counts as near (km/s)
const NEAR = 2500;

// The lines of the catalogue near the chosen line, without the chosen line. The nearest line comes
// first. The velocities are optical for wavelengths, and radio for frequencies (see useLines).

function othersNear(
  rests: { name: string; rest: string }[],
  velocities: LineRest[],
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

// The text of a rest for the user, with 7 digits and the symbol of the unit
export function restText(rest: string): string {
  const [value, unit] = rest.split(' ');
  return `${significant(Number(value), 7)} ${unitText(unit)}`;
}
