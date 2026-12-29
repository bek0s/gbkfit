// The instrument of an observation in its sheet: the parts its kind takes
// (of its primary beam, its PSF and its LSF), a section each (see
// ui/section), with its width at its title (the FWHM the server measures)
// and an eye that hides it in the picture. A part is none (a perfect one),
// one of the project shared by name (its options shown as they are there:
// opened, or made its own to change them), or its own, of a type (and of a
// form of it, e.g. a Gaussian by its dispersion or by the axes of a beam),
// its options rows of the schema; the menu of its shape chooses which, and
// copies the beam of a dataset (as a PSF).
import {
  formLabel,
  formsOf,
  isObject,
  optionTitle,
  propertiesOf,
  requiredOf,
  retyped,
  typesOf,
  withKey,
  type Options,
  type Schema,
} from '../../components/schema';
import { OptionRow, pairText, type RowsContext } from '../../components/OptionRows';
import { objectAt, type Ellipse } from './model';
import { ProblemField } from '../../components/Problems';
import { ChoiceBox, Row } from '../../components/ui/rows';
import { DropMenu, type MenuEntry } from '../../components/ui/overlays';
import { Button, Caret } from '../../components/ui/basics';
import { EyeButton } from '../../components/ui/pieces';
import { Section } from '../../components/ui/section';
import { unitText } from '../../components/units';
import { readable } from '../../components/format';

// A piece of options of an observation (a part of its instrument, its
// noise): the family of its options in the schema (its key), its title,
// what it is in a sentence, the folder of the project its shared ones are
// in (none: they are not shared), and what none of it is
export interface PartOf {
  key: string;
  title: string;
  what: string;
  folder: string | null;
  none: string;
  // Whether it is to be said that there is none
  needed?: boolean;
}

// The parts of an instrument
const PARTS: PartOf[] = [
  {
    key: 'primary_beam',
    title: 'Primary beam',
    what: 'primary beam',
    folder: null,
    none: 'No attenuation',
  },
  {
    key: 'psf',
    title: 'PSF',
    what: 'PSF',
    folder: 'psfs',
    none: 'A perfect instrument',
    needed: true,
  },
  {
    key: 'lsf',
    title: 'LSF',
    what: 'LSF',
    folder: 'lsfs',
    none: 'A perfect spectrograph',
    needed: true,
  },
];

export function InstrumentSections({
  ctx,
  options,
  takes,
  onChange,
  shared,
  widths,
  datasets,
  onCopyBeam,
  hidden,
  onHide,
}: {
  ctx: RowsContext;
  options: Options;
  // The parts its kind takes (see instrumentParts)
  takes: string[];
  onChange: (options: Options) => void;
  // The options of the shared parts it names, as read (by part; undefined
  // while read, null if they cannot be), and the width of each part in
  // words (see psfText and lsfText)
  shared: Partial<Record<string, Options | null>>;
  widths: Partial<Record<string, string | null>>;
  // The datasets of the project, and what copies the beam of one
  datasets: string[];
  onCopyBeam: (dataset: string) => void;
  // The parts hidden in the picture (not saved), and what hides or shows
  // one
  hidden: ReadonlySet<string>;
  onHide: (key: string) => void;
}) {
  const instrument = objectAt(options, 'instrument');
  const set = (key: string, value: unknown) => {
    const next = withKey(instrument, key, value);
    onChange(withKey(options, 'instrument', Object.keys(next).length ? next : undefined));
  };
  return (
    <>
      {PARTS.filter((part) => takes.includes(part.key)).map((part) => {
        const { key, title } = part;
        const value = instrument[key];
        const path = ['instrument', key];
        const pick = (
          <PartPick
            ctx={ctx}
            part={part}
            value={value}
            beams={
              key === 'psf' ? datasets.map((d) => ({ label: d, onClick: () => onCopyBeam(d) })) : []
            }
            onChange={(next) => set(key, next)}
          />
        );
        // (one that need not be said, while there is none, is a row alone)
        if (value == null && !part.needed) {
          return (
            <div key={key} className="sh-block" id={`ob-${key}`}>
              <ProblemField path={path} label={title}>
                <Row heading title={title} box={pick} />
              </ProblemField>
            </div>
          );
        }
        return (
          <Section
            key={key}
            id={`ob-${key}`}
            title={title}
            note={
              value == null
                ? part.none.toLowerCase()
                : key === 'primary_beam'
                  ? beamText(value)
                  : widths[key]
            }
            actions={
              value != null && (
                <EyeButton
                  what={`the ${title}`}
                  isHidden={hidden.has(key)}
                  onClick={() => onHide(key)}
                />
              )
            }
          >
            <ProblemField path={path} label={title}>
              <Row title="Shape" box={pick} />
              <PartRows
                ctx={ctx}
                part={part}
                path={path}
                value={value}
                shared={shared[key]}
                onChange={(next) => set(key, next)}
              />
            </ProblemField>
          </Section>
        );
      })}
    </>
  );
}

// What a part is, a menu: none, of its own of a type, one of the project
// shared by name, or (a PSF) the beam of a dataset
export function PartPick({
  ctx,
  part,
  value,
  beams = [],
  onChange,
}: {
  ctx: RowsContext;
  part: PartOf;
  value: unknown;
  beams?: MenuEntry[];
  onChange: (value: unknown) => void;
}) {
  const { defs, blocks } = ctx;
  const named = typeof value === 'string' ? value : null;
  const own = isObject(value) ? value : null;
  const types = typesOf(defs, part.key);
  const names = part.folder ? (blocks[part.folder] ?? []) : [];
  // (none, said so, or not: see PartOf)
  const isUnsaid = value === undefined && part.needed === true;
  const text = named
    ? `${named} · shared`
    : own
      ? (types.find((t) => t.value === own.type)?.label ?? String(own.type))
      : isUnsaid
        ? 'Not given'
        : 'None';
  return (
    <DropMenu
      label={`The ${part.what}`}
      width={300}
      search
      filters
      entries={[
        {
          label: 'None',
          description: part.none,
          current: value == null && !isUnsaid,
          onClick: () => onChange(part.needed ? null : undefined),
        },
        { section: 'Of its own' },
        ...types.map((t) => ({
          label: t.label,
          description: t.description,
          current: own?.type === t.value,
          onClick: () => onChange(retyped(defs, part.key, own ?? {}, t.value)),
        })),
        ...(names.length
          ? [
              { section: 'Shared' },
              ...names.map((name) => ({
                label: name,
                current: name === named,
                onClick: () => onChange(name),
              })),
            ]
          : []),
        ...(beams.length ? [{ section: 'Beam of a dataset' }, ...beams] : []),
      ]}
      target={
        <button type="button" className="sh-num sh-choice" title={text}>
          <span data-default={value == null || undefined}>{text}</span>
          <Caret />
        </button>
      }
    />
  );
}

// The rows of the options of a part: its own, or those of the shared one
// it names, as they are there, with what opens it and what makes it its
// own
export function PartRows({
  ctx,
  part,
  path,
  value,
  shared,
  onChange,
}: {
  ctx: RowsContext;
  part: PartOf;
  path: (string | number)[];
  value: unknown;
  shared: Options | null | undefined;
  onChange: (value: unknown) => void;
}) {
  if (isObject(value))
    return <OwnRows ctx={ctx} family={part.key} path={path} value={value} onChange={onChange} />;
  if (typeof value !== 'string') return null;
  const { folder } = part;
  const canOpen =
    folder !== null && ctx.openBlock !== undefined && (ctx.blocks[folder] ?? []).includes(value);
  return (
    <>
      <SharedRows defs={ctx.defs} family={part.key} name={value} options={shared} />
      <div className="ob-part-acts">
        {canOpen && (
          <Button kind="small" onClick={() => ctx.openBlock?.(folder, value)}>
            Open {value}
          </Button>
        )}
        {shared && (
          <Button kind="small" onClick={() => onChange({ ...shared })}>
            Make it its own
          </Button>
        )}
      </div>
    </>
  );
}

// The rows of a part of its own: the form of its type (if it has several,
// e.g. a Gaussian by its dispersion, its FWHM, the axes of a beam, or a
// header), and its options. A form is told by its required options (see
// formsOf): those still to give are null, not left out, so that the form
// stays as it is chosen or emptied. An option that makes another form
// (e.g. the error map of a noise, in the form of an RMS) has a row only
// once it is given; its problems are at the option that makes this one.
export function OwnRows({
  ctx,
  family,
  path,
  value,
  onChange,
}: {
  ctx: RowsContext;
  family: string;
  path: (string | number)[];
  value: Options;
  onChange: (value: Options) => void;
}) {
  const { defs } = ctx;
  const { form, forms } = formsOf(defs, family, value);
  const properties = form ? propertiesOf(form) : {};
  const others = forms.filter((m) => m !== form);
  const keys = Object.keys(properties).filter((key) => key !== 'type');
  const makes = keys.find((key) => !others.some((m) => key in propertiesOf(m)));
  const elsewhere = keys.filter(
    (key) =>
      makes &&
      value[key] == null &&
      !requiredOf(form).includes(key) &&
      others.some((m) => requiredOf(m).includes(key)),
  );
  const row = (key: string) => (
    <OptionRow
      key={key}
      ctx={ctx}
      name={key}
      node={properties[key]}
      value={value[key]}
      path={[...path, key]}
      onChange={(next) =>
        onChange(
          withKey(
            value,
            key,
            next === undefined && form && requiredOf(form).includes(key) ? null : next,
          ),
        )
      }
    />
  );
  return (
    <>
      {forms.length > 1 && form && (
        <Row
          title="Given by"
          box={
            <FormPick
              forms={forms}
              form={form}
              onPick={(next) => {
                // (the options of the new form that the old has kept, but
                // those that made the old one (e.g. the error map of a
                // noise, which one of an RMS can take too); its required
                // others to give)
                const made = requiredOf(form).filter((key) => !requiredOf(next).includes(key));
                const kept = Object.keys(propertiesOf(next)).filter(
                  (key) => key in value && !made.includes(key),
                );
                const given = requiredOf(next).filter((key) => !(key in value));
                onChange({
                  type: value.type,
                  ...Object.fromEntries(kept.map((key) => [key, value[key]])),
                  ...Object.fromEntries(given.map((key) => [key, null])),
                });
              }}
            />
          }
        />
      )}
      {keys
        .filter((key) => !elsewhere.includes(key))
        .map((key) =>
          key === makes
            ? elsewhere.reduce(
                (shown, other) => (
                  <ProblemField
                    key={key}
                    path={[...path, other]}
                    label={optionTitle(properties[key], key)}
                  >
                    {shown}
                  </ProblemField>
                ),
                row(key),
              )
            : row(key),
        )}
    </>
  );
}

// The forms of a type to choose, each by what sets it apart (see
// formLabel: e.g. 'Major FWHM, Minor FWHM')
function FormPick({
  forms,
  form,
  onPick,
}: {
  forms: Schema[];
  form: Schema;
  onPick: (form: Schema) => void;
}) {
  const label = (m: Schema) => formLabel(m, forms);
  return (
    <ChoiceBox
      label="The form of its options"
      text={label(form)}
      entries={forms.map((m) => ({
        label: label(m),
        current: m === form,
        onClick: () => m !== form && onPick(m),
      }))}
    />
  );
}

// The options of a shared part as they are there, a row each, read only
function SharedRows({
  defs,
  family,
  name,
  options,
}: {
  defs: RowsContext['defs'];
  family: string;
  name: string;
  options: Options | null | undefined;
}) {
  // (none if it cannot be read: its problem is at the part)
  if (options === undefined) return <p className="sh-note">Reading {name}…</p>;
  if (options === null) return null;
  const properties = propertiesOf(formsOf(defs, family, options).form ?? {});
  return (
    <>
      {Object.entries(options)
        .filter(([key]) => key !== 'type')
        .map(([key, v]) => (
          <Row
            key={key}
            title={optionTitle(properties[key], key)}
            titleProps={{ title: `Set in ${name}` }}
            unit={
              typeof properties[key]?.unit === 'string'
                ? unitText(properties[key].unit as string)
                : ''
            }
            box={
              <span className={typeof v === 'number' ? 'sh-num ob-ro' : 'sh-num sh-text ob-ro'}>
                {valueText(v)}
              </span>
            }
          />
        ))}
    </>
  );
}

function valueText(value: unknown): string {
  if (typeof value === 'number') return readable(value, 4);
  if (typeof value === 'string') return value;
  if (Array.isArray(value) && value.every((v) => typeof v === 'number')) return pairText(value);
  return '…';
}

// The width of a PSF in words: the FWHM of its axes (one, if it is round),
// and how many pixels of a size (arcsec; null: not known) it spans
export function psfText(psf: Ellipse | null, pixel: number | null): string | null {
  if (psf === null) return null;
  const isRound = Math.abs(psf.major - psf.minor) <= 1e-3 * psf.major;
  const across = pixel === null ? '' : `, ${readable(psf.major / pixel, 2)} pixels`;
  return `FWHM ${readable(psf.major, 3)}″${isRound ? '' : ` × ${readable(psf.minor, 3)}″`}${across}`;
}

// The width of an LSF in words: its FWHM (km/s; null: it has none, e.g. a
// Hanning smoothing), and how many channels of a width (km/s; null: not
// known) it spans
export function lsfText(fwhm: number | null, channel: number | null): string {
  if (fwhm === null) return 'More than one peak';
  return `FWHM ${readable(fwhm, 3)} km/s${channel === null ? '' : `, ${readable(fwhm / channel, 2)} channels`}`;
}

// The width of a primary beam in words, as given
function beamText(value: unknown): string | null {
  return isObject(value) && typeof value.fwhm === 'number'
    ? `FWHM ${readable(value.fwhm, 3)}″`
    : null;
}
