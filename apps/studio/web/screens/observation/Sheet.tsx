// The sheet of an observation (see ui/field/fields and
// ui/sheet/section): its kind first (a menu of every kind, each with
// what it is in a line), which decides the rest; what its kind alone
// has (e.g. its slit, its UV coverage); its sampling, with a menu that
// makes it like a dataset; its instrument (see Instrument); and its
// light and noise: what it sees, the noise of its mock data, and, shown
// as asked, how its model is matched to data, and how accurately and
// fast it is made. Every option of the observation is in one of them, a
// row of the schema (see OptionRows); what its rows make (e.g. the
// field of its pixels) is said at the title of its section. The
// library's problems are at their rows, and counted in the bar.
import type { ReactNode } from 'react';
import {
  formsOf,
  memberOf,
  optionAbout,
  propertiesOf,
  resolve,
  typesOf,
  withKey,
  type Options,
  type Schema,
} from '@/entities/library/schema';
import {
  ACCURACY_KEYS,
  CHANNEL_KEYS,
  familyTypesOf,
  givenCount,
  hasOption,
  kindsOf,
  MATCHING_KEYS,
  objectAt,
  OWN_SECTIONS,
  PLACE_KEYS,
  retypedObservation,
  samplingKeys,
  withPath,
} from '@/entities/observation/observationOptions';
import { BandRows } from '@/features/options/Bands';
import { FROM_DATA, OptionRow, OptionRows, type RowsContext } from '@/features/options/OptionRows';
import { useLines, type ObservationSampling } from '@/shared/api/queries';
import { readable } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { Caret } from '@/shared/ui/button/buttons';
import { ChoiceBox, Row } from '@/shared/ui/field/fields';
import { DropMenu } from '@/shared/ui/overlay/overlays';
import { countText, MoreRows } from '@/shared/ui/sheet/more';
import { Section } from '@/shared/ui/sheet/section';
import { ProblemField } from '@/shared/ui/state/Problems';
import { PartPick, PartRows, type PartOf } from './Instrument';

// ---------------------------------------------------------------------------
// The kind

export function KindBlock({
  ctx,
  options,
  member,
  onChange,
}: {
  ctx: RowsContext;
  options: Options;
  member: Schema | undefined;
  onChange: (options: Options) => void;
}) {
  const kinds = kindsOf(ctx.defs);
  const current = kinds.find((k) => k.type === options.type);
  return (
    <div className="sh-block" id="ob-kind">
      <ProblemField path={[]} label="The observation">
        <Row
          heading
          title="Kind"
          sub={current?.line ?? ' '}
          box={
            <ChoiceBox
              label="Its kind"
              text={
                current?.title ?? (options.type === undefined ? 'Choose' : String(options.type))
              }
              title={typeof member?.description === 'string' ? member.description : undefined}
              width={320}
              entries={kinds.map((k) => ({
                label: k.title,
                description: k.line,
                current: k.type === options.type,
                onClick: () =>
                  k.type !== options.type &&
                  onChange(
                    retypedObservation(
                      options,
                      member,
                      memberOf(ctx.defs, 'observation', k.type),
                      k.type,
                      ctx.defs,
                    ),
                  ),
              }))}
            />
          }
        />
      </ProblemField>
    </div>
  );
}

// ---------------------------------------------------------------------------
// The sampling

// The options of a sampling of pixels shown first: the number and the
// size of its pixels
const FIRST_KEYS = ['size', 'step'];

// What the kind of an observation alone has (e.g. its slit), in sections
// of their own, and its sampling: its pixels and their size first, as the
// library's grids give them, its channels, and, shown as asked, where it
// is on the sky; what they make at its title (the field of the pixels, the
// velocities of the channels). The first of the sections has the menu that
// copies a dataset: its kind, its sampling and its beam.
export function SamplingSections({
  ctx,
  options,
  member,
  sampling,
  onChange,
  datasets,
  onCopy,
}: {
  ctx: RowsContext;
  options: Options;
  member: Schema;
  sampling: ObservationSampling | undefined;
  onChange: (options: Options) => void;
  datasets: { name: string; kind: string }[];
  onCopy: (dataset: string) => void;
}) {
  const properties = propertiesOf(member);
  const all = samplingKeys(member);
  const own = OWN_SECTIONS.map((section) => ({
    ...section,
    keys: section.keys.filter((key) => all.includes(key)),
  })).filter(({ keys }) => keys.length > 0);
  const keys = all.filter((key) => !own.some((section) => section.keys.includes(key)));
  const first = FIRST_KEYS.filter((key) => keys.includes(key));
  const placed = keys.filter((key) => PLACE_KEYS.includes(key));
  const shown = [...first, ...keys.filter((key) => !placed.includes(key) && !first.includes(key))];
  const set = (key: string, value: unknown) => onChange(withKey(options, key, value));
  const copy = (
    <DropMenu
      label="Copy a dataset"
      at="end"
      width={260}
      entries={[
        ...(datasets.length > 0
          ? [
              { section: 'Datasets' },
              ...datasets.map(({ name, kind }) => ({
                label: name,
                description: kind,
                onClick: () => onCopy(name),
              })),
            ]
          : [{ label: 'No datasets yet', onClick: () => {}, disabled: true }]),
        { line: true },
        {
          label: 'By default',
          description: 'Removes its sampling options',
          onClick: () =>
            onChange(
              Object.fromEntries(Object.entries(options).filter(([key]) => !all.includes(key))),
            ),
        },
      ]}
      target={
        <button
          type="button"
          className="section-menu"
          title="Copy the kind, sampling and beam of a dataset"
        >
          Copy from
          <Caret />
        </button>
      }
    />
  );
  // (a dataset that cannot be copied is a problem of the sampling)
  const home = (rows: ReactNode) => (
    <ProblemField path={['sampling']} label="Sampling">
      {rows}
    </ProblemField>
  );
  const copyInOwn = keys.length === 0;
  return (
    <>
      {own.map(({ id, title, keys }, i) => {
        const rows = (
          <OptionRows
            ctx={ctx}
            node={member}
            keys={keys}
            value={options}
            path={[]}
            onChange={onChange}
          />
        );
        return (
          <Section key={id} id={`ob-${id}`} title={title} actions={copyInOwn && i === 0 && copy}>
            {copyInOwn && i === 0 ? home(rows) : rows}
          </Section>
        );
      })}
      {keys.length > 0 && (
        <Section
          id="ob-sampling"
          title="Sampling"
          note={samplingText(
            sampling,
            keys.some((key) => ctx.fromData?.includes(key)),
          )}
          actions={copy}
        >
          {home(
            <>
              {shown.map((key) =>
                key === 'spectral' ? (
                  <ChannelRows
                    key={key}
                    ctx={ctx}
                    node={properties.spectral}
                    value={objectAt(options, 'spectral')}
                    onChange={(value) =>
                      set('spectral', Object.keys(value).length ? value : undefined)
                    }
                  />
                ) : (
                  <OptionRow
                    key={key}
                    ctx={ctx}
                    name={key}
                    node={properties[key]}
                    value={options[key]}
                    path={[key]}
                    onChange={(value) => set(key, value)}
                  />
                ),
              )}
              {placed.length > 0 && (
                <MoreRows
                  id="ob-place"
                  title="On the sky"
                  summary={countText(givenCount(options, placed))}
                >
                  <OptionRows
                    ctx={ctx}
                    node={member}
                    keys={placed}
                    value={options}
                    path={[]}
                    onChange={onChange}
                  />
                </MoreRows>
              )}
            </>,
          )}
        </Section>
      )}
    </>
  );
}

// The field and the velocities of a sampling (e.g. '684″, 200 to 656
// km/s'); of one from the data, its channels, which no row has
function samplingText(sampling: ObservationSampling | undefined, isFromData: boolean): string {
  const { field = null, channels = null } = sampling ?? {};
  if (isFromData)
    return [
      FROM_DATA.toLowerCase(),
      channels && `${channels.size} channels of ${readable(Math.abs(channels.step), 3)} km/s`,
    ]
      .filter(Boolean)
      .join(', ');
  const [w, h] = field?.size ?? [0, 0];
  const across =
    field &&
    (Math.abs(w - h) < 1e-6 * w ? `${readable(w, 3)}″` : `${readable(w, 3)}″ × ${readable(h, 3)}″`);
  return [
    across,
    channels && `${readable(channels.first, 4)} to ${readable(channels.last, 4)} km/s`,
  ]
    .filter(Boolean)
    .join(', ');
}

// The rows of a spectral axis: its channels (how many, how wide, the
// velocity of the reference one, and their convention), and its other
// options, shown as asked
function ChannelRows({
  ctx,
  node,
  value,
  onChange,
}: {
  ctx: RowsContext;
  node: Schema;
  value: Options;
  onChange: (value: Options) => void;
}) {
  const axis = (((resolve(node, ctx.defs).anyOf ?? []) as Schema[])
    .map((n) => resolve(n, ctx.defs))
    .find((n) => n.properties) ?? resolve(node, ctx.defs)) as Schema;
  const more = Object.keys(propertiesOf(axis)).filter((key) => !CHANNEL_KEYS.includes(key));
  return (
    <ProblemField path={['spectral']} label="Channels">
      <OptionRows
        ctx={ctx}
        node={axis}
        keys={CHANNEL_KEYS}
        value={value}
        path={['spectral']}
        onChange={onChange}
      />
      <MoreRows
        id="ob-channels-more"
        title="More of the channels"
        summary={countText(givenCount(value, more))}
      >
        <OptionRows
          ctx={ctx}
          node={axis}
          keys={more}
          value={value}
          path={['spectral']}
          onChange={onChange}
        />
      </MoreRows>
    </ProblemField>
  );
}

// ---------------------------------------------------------------------------
// Its light and its noise

export function LightSection({
  ctx,
  options,
  member,
  noise,
  onChange,
}: {
  ctx: RowsContext;
  options: Options;
  member: Schema;
  // The options of the noise model of the project it names, as read (see
  // PartRows)
  noise: Options | null | undefined;
  onChange: (options: Options) => void;
}) {
  const properties = propertiesOf(member);
  return (
    <Section id="ob-light" title={hasOption(member, 'tracer') ? 'Light and noise' : 'Noise'}>
      {hasOption(member, 'tracer') && (
        <TracerRows ctx={ctx} options={options} member={member} onChange={onChange} />
      )}
      {hasOption(member, 'noise') && (
        <ProblemField path={['noise']} label="Noise">
          <Row
            title="Noise"
            titleProps={{ title: optionAbout(properties.noise, 'noise') }}
            box={
              <PartPick
                ctx={ctx}
                part={NOISE}
                value={options.noise}
                onChange={(next) => onChange(withKey(options, 'noise', next))}
              />
            }
          />
          {options.noise != null && (
            <div className="ob-group">
              <PartRows
                ctx={ctx}
                part={NOISE}
                path={['noise']}
                value={options.noise}
                shared={noise}
                onChange={(next) => onChange(withKey(options, 'noise', next))}
              />
            </div>
          )}
        </ProblemField>
      )}
      <MatchingRows ctx={ctx} options={options} properties={properties} onChange={onChange} />
      <AccuracyRows ctx={ctx} options={options} member={member} onChange={onChange} />
    </Section>
  );
}

// The noise of its mock data: none, one of the project (shared by name),
// or its own, of a type
const NOISE: PartOf = {
  key: 'noise',
  title: 'Noise',
  what: 'noise model',
  folder: 'noise',
  none: 'No mock data',
};

// What its data trace of the light of the components: its tracer (lines, a
// continuum in a band, or the velocities of stars), by default that of its
// kind, and the options of its type (the lines of the catalogue to choose
// from; none: all of them); the band of an image also by default
function TracerRows({
  ctx,
  options,
  member,
  onChange,
}: {
  ctx: RowsContext;
  options: Options;
  member: Schema;
  onChange: (options: Options) => void;
}) {
  const catalogue = (useLines().data ?? []) as { name: string }[];
  const value = options.tracer;
  const set = (next: unknown) => onChange(withKey(options, 'tracer', next));
  const taken = familyTypesOf(member, 'tracer', ctx.defs);
  const types = typesOf(ctx.defs, 'tracer', taken);
  const own =
    value !== null && typeof value === 'object' && !Array.isArray(value)
      ? (value as Options)
      : null;
  // (that in use: the first that the kind takes, by default)
  const used: Options = own ?? { type: taken?.[0] };
  const form = formsOf(ctx.defs, 'tracer', used).form;
  const properties = form ? propertiesOf(form) : {};
  const typed = types.find((t) => t.value === own?.type);
  const rows = own ? Object.keys(properties).filter((key) => key !== 'type' && key !== 'band') : [];
  return (
    <ProblemField path={['tracer']} label="Tracer">
      <Row
        title="Tracer"
        titleProps={{ title: optionAbout(propertiesOf(member).tracer, 'tracer') }}
        box={
          <ChoiceBox
            label="What its data trace of the light"
            text={own ? (typed?.label ?? String(own.type)) : <span data-default>By default</span>}
            entries={[
              { label: 'By default', current: value == null, onClick: () => set(undefined) },
              ...types.map((t) => ({
                label: t.label,
                description: t.description,
                current: own?.type === t.value,
                onClick: () => set({ type: t.value }),
              })),
            ]}
          />
        }
      />
      {(properties.band !== undefined || rows.length > 0) && (
        <div className="ob-group">
          {properties.band && (
            <BandRows
              ctx={ctx}
              node={properties.band}
              value={used.band}
              path={['tracer', 'band']}
              onChange={(next) => set(withKey(used, 'band', next))}
            />
          )}
          {rows.map((key) => (
            <OptionRow
              key={key}
              ctx={ctx}
              name={key}
              node={properties[key]}
              value={own?.[key]}
              path={['tracer', key]}
              choices={key === 'lines' ? catalogue.map((l) => l.name) : undefined}
              none={key === 'lines' ? 'all' : 'none'}
              onChange={(next) => set(withKey(own ?? {}, key, next))}
            />
          ))}
        </div>
      )}
    </ProblemField>
  );
}

// The offsets of its frame that a fit can fit, an option of two switches
const OFFSETS = [
  {
    key: 'position',
    title: 'Fit a position offset',
    description: 'A shift of its frame on the sky, fitted ({name}_dx, {name}_dy).',
  },
  {
    key: 'velocity',
    title: 'Fit a velocity offset',
    description: 'A shift of its velocities, fitted ({name}_dv).',
  },
];

// How its model is matched to the data a fit pairs it with: its unit is
// said while the rest is not shown
function MatchingRows({
  ctx,
  options,
  properties,
  onChange,
}: {
  ctx: RowsContext;
  options: Options;
  properties: Record<string, Schema>;
  onChange: (options: Options) => void;
}) {
  const keys = MATCHING_KEYS.filter((key) => key in properties);
  if (keys.length === 0) return null;
  const offsets = objectAt(options, 'offsets');
  const others = givenCount(
    options,
    keys.filter((key) => key !== 'unit'),
  );
  const summary =
    typeof options.unit === 'string'
      ? [`unit ${unitText(options.unit)}`, others > 0 && countText(others)]
          .filter(Boolean)
          .join(', ')
      : countText(others);
  return (
    <MoreRows id="ob-matching" title="Matching the data" summary={summary}>
      {keys.map((key) =>
        key === 'offsets' ? (
          <ProblemField key={key} path={['offsets']} label="Offsets">
            {/* (of velocities, of data that have them) */}
            {OFFSETS.filter((offset) => offset.key !== 'velocity' || 'spectral' in properties).map(
              (offset) => (
                <OptionRow
                  key={offset.key}
                  ctx={ctx}
                  name={offset.key}
                  title={offset.title}
                  node={{ type: 'boolean', default: false, description: offset.description }}
                  value={offsets[offset.key]}
                  path={['offsets', offset.key]}
                  onChange={(value) => onChange(withPath(options, ['offsets', offset.key], value))}
                />
              ),
            )}
          </ProblemField>
        ) : (
          <OptionRow
            key={key}
            ctx={ctx}
            name={key}
            node={properties[key]}
            value={options[key]}
            path={[key]}
            onChange={(value) => onChange(withKey(options, key, value))}
          />
        ),
      )}
    </MoreRows>
  );
}

// How accurately and fast its model is made
function AccuracyRows({
  ctx,
  options,
  member,
  onChange,
}: {
  ctx: RowsContext;
  options: Options;
  member: Schema;
  onChange: (options: Options) => void;
}) {
  const keys = ACCURACY_KEYS.filter((key) => hasOption(member, key));
  if (keys.length === 0) return null;
  return (
    <MoreRows
      id="ob-accuracy"
      title="Accuracy and speed"
      summary={countText(givenCount(options, keys))}
    >
      <OptionRows
        ctx={ctx}
        node={member}
        keys={keys}
        value={options}
        path={[]}
        onChange={onChange}
      />
    </MoreRows>
  );
}
