// The spectral axis of a cube, in its sheet: a row for each of its options
// (its type, its unit, the convention of its velocities, and the line that
// is 0 km/s, at the redshift of the galaxy). Each shows what the header
// says, or a field, once the library finds a problem of that option (see
// the server's ArrayProblem) or one is given; a row with a problem is
// marked, and says it on hover (see components/Problems). No rule is the
// page's: the library describes the file again with each option given.
import type { ReactNode } from 'react';
import { useEffect } from 'react';
import type { ArrayProblem } from '../../api/client';
import type { CatalogueLine } from '../../api/client';
import { useLineRests, useLineVelocities, useSchema } from '../../api/queries';
import { keptAxes, keptAxisUnits } from '../../components/arrays';
import { ProblemField } from '../../components/Problems';
import { choicesOf, type Defs, type Schema } from '../../components/schema';
import { Choice, NumberField } from '../../components/ui/inputs';
import type { Velocity } from '../../api/queries';
import { axisRange, catalogueLineOf, catalogueRests, LINE_UNITS, restOf, spectrumOf, type AxisChoice, type Resolved, type Spectral, type SpectralKind } from './model';
import { significant } from '../../components/format';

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
  return data.problems.some((problem) => problem.path[0] === 'spectral') || spectralKind !== null || convention !== null || line.trim() !== '' || axisUnit !== '';
}

export function SpectralFields({ resolved, onChange }: { resolved: Resolved; onChange?: (spectral: Spectral) => void }) {
  const { draft, arrays } = resolved;
  const { spectral } = draft;
  const data = arrays.cube?.found.data;
  const spectrum = spectrumOf(data);
  // (the type of the axis in its header, and the kind given, if any)
  const axis = data ? keptAxes(data)[2] : '';
  const kinds = useAxisChoices('kind');
  const said = kinds.find(({ value }) => value === spectral.kind);
  const conventions = useAxisChoices('convention');
  // (the unit of the line: one of those of the axis, or the one given; none,
  // or one of the other kind of axis with its number, becomes the first of
  // those of the axis)
  const listed = spectrum ? LINE_UNITS[spectrum] : [];
  const units = spectral.unit === '' || listed.includes(spectral.unit) ? listed : [...listed, spectral.unit];
  useEffect(() => {
    if (!onChange || !spectrum) return;
    if (spectral.unit === '') onChange({ ...spectral, unit: listed[0] });
    else if (LINE_UNITS[spectrum === 'wavelength' ? 'frequency' : 'wavelength'].includes(spectral.unit)) onChange({ ...spectral, unit: listed[0], line: '' });
  });
  // (the lines of the catalogue, in the units and the medium of the axis,
  // the one whose rest is typed, and their velocities from it)
  const medium = data?.spectral_medium ?? null;
  const unit = spectral.unit || units[0];
  const inUnits = useLineRests(spectrum ? units : [], medium);
  const restsIn = (unit: string) => catalogueRests(inUnits[unit] ?? []);
  const rests = restsIn(unit);
  const chosen = catalogueLineOf(rests, spectral.line);
  const line = Number(spectral.line);
  const velocities = useLineVelocities(spectrum && line > 0 ? `${spectral.line} ${unit}` : null, medium).data ?? [];
  // (another unit keeps a line of the catalogue, in that unit)
  const setUnit = (unit: string) => {
    const kept = chosen === null ? undefined : restsIn(unit).find(({ name }) => name === chosen);
    onChange?.({ ...spectral, unit, line: kept ? kept.rest : spectral.line });
  };
  if (data === undefined) return null;
  const at = (option: string) => problemAt(data.problems, option);
  const [kindProblem, unitProblem, conventionProblem, restProblem] = ['spectral.kind', 'spectral.unit', 'spectral.convention', 'spectral.rest'].map(at);
  const rest = restOf(spectral);
  const restWord = spectrum === 'wavelength' ? 'wavelength' : 'frequency';
  const others = othersNear(rests, velocities, chosen, line);
  const fixed = (text: string) => <span className="sp-fixed">{text || '—'}</span>;
  return (
    <div className="sp-rows">
      <Row label="Kind" option="kind">
        {!(kindProblem || spectral.kind) ? (
          fixed(axis)
        ) : onChange ? (
          <Choice
            items={kinds.map(({ value, title }) => ({ value, label: title }))}
            value={spectral.kind ?? ''}
            placeholder="Choose"
            label="What the values of the spectral axis are"
            onChange={(kind) => onChange({ ...spectral, kind: kind as SpectralKind })}
          />
        ) : (
          fixed(said ? said.title : '')
        )}
      </Row>
      <Row label="Unit" option="unit">
        {!(unitProblem || spectral.axisUnit) ? (
          fixed(keptAxisUnits(data)[2] ?? '')
        ) : onChange ? (
          <Choice
            items={AXIS_UNITS.map((item) => ({ ...item, description: item.quantity === data.spectral_quantity ? axisRange(data.spectral_values, item.value) : undefined }))}
            value={spectral.axisUnit}
            placeholder="Choose"
            label="The unit of the spectral axis"
            onChange={(axisUnit) => onChange({ ...spectral, axisUnit })}
          />
        ) : (
          fixed(spectral.axisUnit)
        )}
      </Row>
      {(conventionProblem || spectral.convention !== null) && (
        <Row label="Velocities" option="convention">
          {onChange ? (
            <Choice
              items={conventions.map(({ value, title }) => ({ value, label: title }))}
              value={spectral.convention ?? ''}
              placeholder="Choose"
              label="The convention of the velocities"
              onChange={(convention) => onChange({ ...spectral, convention: convention as Velocity })}
            />
          ) : (
            fixed(conventions.find(({ value }) => value === spectral.convention)?.title ?? spectral.convention ?? '')
          )}
        </Row>
      )}
      {(restProblem || spectral.line.trim() !== '') && (
        <>
          <Row label="Line" option="rest" note={others.length > 0 ? `Near: ${others.map(({ name, velocity }) => `${name} ${velocity > 0 ? '+' : '−'}${Math.round(Math.abs(velocity))} km/s`).join(', ')}` : undefined}>
            {onChange ? (
              <Choice
                items={rests.map(({ name, rest }) => ({ value: name, label: name, description: `${rest} ${unit}` }))}
                value={chosen ?? ''}
                placeholder={spectral.line.trim() ? 'Other' : 'Choose'}
                label="The line"
                onChange={(name) => onChange({ ...spectral, unit, line: rests.find((line) => line.name === name)?.rest ?? spectral.line })}
              />
            ) : (
              fixed(spectral.line ? `${chosen ? `${chosen}, ` : ''}${spectral.line} ${spectral.unit}` : '')
            )}
          </Row>
          {onChange && (
            <Row label="Rest">
              <div className="ds-inline">
                <NumberField value={spectral.line} label={`The rest ${restWord} of the line`} onChange={(line) => onChange({ ...spectral, line })} />
                <Choice items={units.map((unit) => ({ value: unit, label: unit }))} value={unit} label="The unit of the line" onChange={setUnit} />
              </div>
            </Row>
          )}
          {(onChange || spectral.redshift) && (
            <Row label="Redshift">
              <div className="sp-pair">
                {onChange ? <NumberField value={spectral.redshift} placeholder="0" label="The redshift of the galaxy" onChange={(redshift) => onChange({ ...spectral, redshift })} /> : fixed(spectral.redshift)}
                {/* (the rest that is 0 km/s, at the redshift) */}
                <span className="sp-result">{rest ? `0 km/s = ${restText(rest)}` : ''}</span>
              </div>
            </Row>
          )}
        </>
      )}
    </div>
  );
}

// A row of the axis: its label, and its value or field; the field of the
// problems of its option (none: a row of no option); a note (e.g. the
// lines near the one chosen) on hover of its label
function Row({ label, option, note, children }: { label: string; option?: string; note?: string; children: ReactNode }) {
  const body = (
    <>
      <span className="sp-label" title={note}>
        {label}
      </span>
      <div className="sp-value">{children}</div>
    </>
  );
  if (option === undefined) return <div className="sp-row">{body}</div>;
  return (
    <ProblemField path={['cube', 'spectral', option]} label={option === 'type' || option === 'unit' ? `Spectral ${label.toLowerCase()}` : label} className="sp-row">
      {body}
    </ProblemField>
  );
}

// The choices of an option of a spectral axis in the library (e.g. its
// kinds, or the conventions of its velocities), each with its title
export function useAxisChoices(option: 'kind' | 'convention'): AxisChoice[] {
  const defs = useSchema().data?.$defs as Defs | undefined;
  const node = (defs?.SpectralAxis?.properties as Record<string, Schema> | undefined)?.[option];
  const choices = ((node?.anyOf ?? []) as Schema[]).map(choicesOf).find((found) => found !== null) ?? [];
  return choices.map(({ value, title }) => ({ value: String(value), title }));
}

// The units a spectral axis can be given, by what its values are (the
// library says which fit its type; those that do say what the axis spans
// in each, see axisRange)
const AXIS_UNITS = [
  ...['km/s', 'm/s'].map((value) => ({ value, label: value, group: 'Velocities', quantity: 'velocity' })),
  ...LINE_UNITS.wavelength.map((value) => ({ value, label: value, group: 'Wavelengths', quantity: 'wavelength' })),
  ...LINE_UNITS.frequency.map((value) => ({ value, label: value, group: 'Frequencies', quantity: 'frequency' })),
];

// The lines of the catalogue near the line chosen (within NEAR km/s of it,
// as the velocities of the axis read them: optical of wavelengths, radio
// of frequencies; see useLineVelocities), but it, nearest first
const NEAR = 2500;

function othersNear(rests: { name: string; rest: string }[], velocities: CatalogueLine[], chosen: string | null, line: number): { name: string; velocity: number }[] {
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
function restText(rest: string): string {
  const [value, unit] = rest.split(' ');
  return `${significant(Number(value), 7)} ${{ Angstrom: 'Å', micron: 'µm' }[unit] ?? unit}`;
}
