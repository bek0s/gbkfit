// A response of an instrument, a block of the project: a PSF (how it
// spreads the light of a point on the sky) or an LSF (along the spectrum).
// Its options are a form of the schema of the library (see SchemaForm),
// numbers with sliders, and it is drawn as they change, by the server: at
// its own scale, or on pixels (channels) of a size given or of a dataset of
// the project (an LSF of widths of wavelength or frequency, at the rest of
// a line), as a fraction of its peak, linear or logarithmic (its wings),
// as large as its place allows; with what it amounts to (its widths along
// its axes, the solid angle of its beam, its resolving power) and the
// blocks that name it. Its edits are written to its file when saved (also
// Ctrl+S).
import { useDebouncedValue, useElementSize } from '@mantine/hooks';
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { kept } from '@/entities/dataset/arrays';
import { draftOfDataset, kindOfType } from '@/entities/dataset/dataset';
import { useKindInfo } from '@/entities/dataset/useKindInfo';
import { unitKinds, type Options } from '@/entities/library/schema';
import { objectAt, textAt } from '@/entities/observation/observationOptions';
import { useProjectPath } from '@/entities/project/place';
import { useBlockHead } from '@/features/blocks/BlockMenu';
import { ScreenHead } from '@/features/blocks/ScreenHead';
import { UsedBy } from '@/features/blocks/UsedBy';
import { useEditedBlock } from '@/features/drafts/useEditedBlock';
import { SchemaForm } from '@/features/options/SchemaForm';
import {
  blockPath,
  useDescription,
  useLsfView,
  useObservationSampling,
  usePartDescription,
  usePiece,
  useProject,
  usePsfView,
  useReferences,
  type LsfAt,
  type Medium,
  type Reading,
  type SpectralKindOption,
  type Velocity,
} from '@/shared/api/queries';
import { UNSTRETCHED, type Stretch } from '@/shared/design/colours';
import { contourPath, widthAt, type Width } from '@/shared/lib/contour';
import { grouped, readable, significant, ticks } from '@/shared/lib/format';
import { problemText, type Problem } from '@/shared/lib/problems';
import { unitText } from '@/shared/lib/units';
import { useLast, useLastError } from '@/shared/lib/useLast';
import { ColourBar } from '@/shared/map/ColourBar';
import { PictureName } from '@/shared/map/MapPanel';
import { MapView } from '@/shared/map/MapView';
import { CutPlot } from '@/shared/plot/CutPlot';
import { SpectrumPlot } from '@/shared/plot/SpectrumPlot';
import { ChoiceBox, Fact, NumberInput, Row } from '@/shared/ui/field/fields';
import { splitQuantity, Segments } from '@/shared/ui/field/inputs';
import { UnitMenu, useQuantity } from '@/shared/ui/field/Quantity';
import { LinkIcon, UnlinkIcon } from '@/shared/ui/icons/icons';
import type { MenuEntry } from '@/shared/ui/overlay/overlays';
import { Section } from '@/shared/ui/sheet/section';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/sheet';
import { InPlace } from '@/shared/ui/slots';
import { ProblemField, ProblemsProvider } from '@/shared/ui/state/Problems';
import { BeforeError, Picture, ToolBar, ToolButton, ToolMenu } from '@/shared/ui/view/views';

type Family = 'psf' | 'lsf';

// The type a new PSF or LSF starts as (e.g. one added to a sum; its
// options are the library's start of it)
const FIRST_TYPES: Record<string, string> = { psf: 'gauss', lsf: 'gauss' };

const UNITS: Record<Family, { what: string; of: string }> = {
  psf: { what: 'Pixel size', of: 'pixels' },
  lsf: { what: 'Channel width', of: 'channels' },
};

// The size of the pixels it is drawn on, along x and y (arcsec), of a PSF;
// the width of its channels (km/s), of an LSF (none: its own scale)
type Step = number[] | null;

// (of a PSF, its x and y; of an LSF, its width)
const pairOf = (step: Step): [number, number] | null =>
  step === null ? null : [step[0], step[1] ?? step[0]];
const widthOf = (step: Step): number | null => (step === null ? null : step[0]);

// A size as typed, of its x and y (of an LSF, its width is x): none if
// they are not sizes
function typedStep(x: string, y: string, family: Family): Step {
  const [a, b] = [Number(x), Number(y)];
  if (!(a > 0)) return null;
  if (family === 'lsf') return [a];
  return b > 0 ? [a, b] : null;
}

// The speed of light (km/s), of the resolving power of an LSF (c / FWHM)
const LIGHT = 299792.458;

// What it is drawn on: its own scale, a size typed, or the pixels of an
// observation or of the data of a dataset of the project
type Of = { source: 'dataset' | 'observation'; name: string };
type Drawn = { source: 'own' } | { source: 'typed'; x: string; y: string } | Of;

// The kinds of units of widths of an LSF that span km/s by the rest of a
// line (see the library's VelocityChannel.span), and of those of
// velocities and of pixels (of channels), as the library names them (its
// WIDTH_KINDS)
const BY_REST = ['wavelength', 'frequency'];
const VELOCITY = 'velocity';
const PIXELS = 'pixels';

// How an LSF is drawn (see LsfAt), whether it is drawn yet, whether its
// options are being described (its last drawing stays), the error of its
// options, if any (its last drawing stays, dimmed), and why it is not drawn,
// if it cannot be
type LsfDrawing = {
  at: LsfAt;
  drawable: boolean;
  pending: boolean;
  error: string | null;
  wanting: string | null;
};

// A unit of the widths of an LSF as the library gives it, with its kind
// (e.g. Angstrom, of wavelength)
type LsfWidth = { unit: string; kind: string | null };

// The units of a rest of a line that widths of wavelength or frequency
// span km/s by: those of their kinds, and that of the widths, which a rest
// of a number alone is in
type RestUnits = { kinds: Record<string, string[]>; unit: string };

// What the widths of an LSF are, as the library gives them: the unit it is
// drawn in of its own (see ownUnit), and what they need to be in km/s: the
// rest of a line (of widths of wavelength or frequency; its units), and
// the width of the channels of the data (of widths in pixels, and of the
// Hanning smoothing, of channels); and whether they are known, of the
// options shown (views are asked for only then; those of the options
// before stand in while these are described)
type LsfUnits = { own: string | null; rest: RestUnits | null; channels: boolean; known: boolean };

export function PsfScreen({ name }: { name: string }) {
  return <ResponseScreen family="psf" name={name} />;
}

export function LsfScreen({ name }: { name: string }) {
  return <ResponseScreen family="lsf" name={name} />;
}

function ResponseScreen({ family, name }: { family: Family; name: string }) {
  const project = useProjectPath();
  const folder = `${family}s` as const;
  const edited = useEditedBlock(project, folder, name);
  const { path, options } = edited;
  const [drawn, setDrawn] = useState<Drawn>({ source: 'own' });
  // (drawn as they settle while they change)
  const [settled] = useDebouncedValue(options, 120);
  // (the options drawn: as they settle, or as they are until they first do)
  const shown = settled ?? options;
  const defs = edited.defs ?? {};
  // (what it is drawn on, of an observation or a dataset)
  const of = drawn.source === 'dataset' || drawn.source === 'observation' ? drawn : null;
  const onData = useGridOf(project, family, of);
  const step =
    drawn.source === 'typed'
      ? typedStep(drawn.x, drawn.y, family)
      : of === null
        ? null
        : onData.step;
  // The problems of its options, as the library finds them (and a failure
  // to describe them, one more), all at its options (see Problems); and of
  // an LSF with no error, the units of its widths with their kinds
  const described = usePartDescription(project, family, shown);
  const problems = useMemo<Problem[]>(
    () => [
      ...(described.data?.problems ?? []).map((p) => ({ ...p, message: problemText(p.message) })),
      ...(described.error
        ? [{ severity: 'error' as const, path: [], message: problemText(described.error.message) }]
        : []),
    ],
    [described.data, described.error],
  );
  // How an LSF is drawn: on the data, as the model draws it there, in km/s
  // of the channels of the data at their rest (where its widths are of a
  // unit of wavelength or frequency); or else, of its own, in the unit of
  // its widths, which needs no rest. Its widths as the library gives them
  // (none while they are not known)
  const kinds = useMemo(() => unitKinds(edited.defs ?? {}), [edited.defs]);
  const known = !described.isPlaceholderData;
  const widths = family === 'lsf' ? (described.data?.widths ?? null) : null;
  const byRest = (widths ?? []).filter((width) => BY_REST.includes(width.kind ?? ''));
  const own = widths === null ? null : ownUnit(widths);
  const units: LsfUnits = {
    own,
    rest:
      byRest.length > 0
        ? {
            kinds: Object.fromEntries(
              BY_REST.filter((kind) => byRest.some((width) => width.kind === kind)).map((kind) => [
                kind,
                kinds[kind],
              ]),
            ),
            unit: byRest[0].unit,
          }
        : null,
    channels: (widths ?? []).some((width) => width.kind === PIXELS),
    known: known && widths !== null,
  };
  const rest = of !== null && byRest.length > 0 ? onData.rest : null;
  // (why it is not drawn: none while it is read, or of an error)
  const wanting =
    widths === null
      ? null
      : of === null
        ? own === null
          ? `Widths in ${widths
              .filter((width) => width.kind !== PIXELS)
              .map((width) => unitText(width.unit))
              .join(' and ')} share no axis: choose an observation or a dataset`
          : null
        : byRest.length > 0 && rest === null && !onData.pending
          ? `${of.name} gives no rest of a line, which widths in ${unitText(byRest[0].unit)} need`
          : null;
  const lsf: LsfDrawing = {
    at: {
      step: widthOf(step),
      rest,
      unit: of === null && own !== 'km/s' ? own : null,
      channel: null,
    },
    // (once its widths are known, and on the data, where it has their
    // rest)
    drawable:
      known &&
      widths !== null &&
      (of === null ? own !== null : byRest.length === 0 || rest !== null),
    pending: !known,
    error: problems.find(({ severity }) => severity === 'error')?.message ?? null,
    wanting,
  };
  // (the size of the pixels or channels it is drawn on, as the server drew
  // it (of its own scale, the server's): the query of the preview)
  const psfView = usePsfView(
    project,
    shown ?? {},
    pairOf(step),
    family === 'psf' && project !== null && shown !== undefined,
  );
  const lsfView = useLsfView(
    project,
    shown ?? {},
    lsf.at,
    family === 'lsf' && project !== null && shown !== undefined && lsf.drawable,
  );
  // (of an LSF not drawn, that of what it is drawn on: not of the last one
  // drawn)
  const used: Step =
    family === 'psf'
      ? (psfView.data?.step ?? null)
      : lsf.drawable && lsfView.data
        ? [lsfView.data.step]
        : step;
  const head = useBlockHead(project, folder, name);
  return (
    <ProblemsProvider problems={problems}>
      <section className="screen response-screen">
        <ScreenHead title={head.title} saving={edited} menu={head.menu} />
        {edited.error && <p className="error screen-error">{edited.error.message}</p>}
        {options !== undefined && shown !== undefined && (
          <SheetLayout
            picture={
              <Preview
                family={family}
                project={project}
                options={shown}
                step={step}
                lsf={lsf}
                pixels={
                  <DrawnOn
                    family={family}
                    project={project}
                    path={path}
                    drawn={drawn}
                    onDrawn={setDrawn}
                    used={used}
                    unit={lsf.at.unit ?? 'km/s'}
                  />
                }
                problem={of === null ? null : onData.problem}
              />
            }
            sheet={
              <Sheet label={`The ${family.toUpperCase()}`}>
                <Section id={`${family}-options`} title={family.toUpperCase()}>
                  {edited.defs ? (
                    <ProblemField path={[]} label="Options">
                      <SchemaForm
                        defs={defs}
                        def={family}
                        project={project}
                        value={options}
                        onChange={edited.set}
                        path={[]}
                        firstTypes={FIRST_TYPES}
                        typeTitle="Shape"
                        sliders
                      />
                    </ProblemField>
                  ) : (
                    <p className="note">Reading the options of the library…</p>
                  )}
                </Section>
                {family === 'psf' ? (
                  <PsfProperties project={project} options={shown} step={step} />
                ) : (
                  edited.defs && (
                    <LsfProperties project={project} path={path} options={shown} units={units} />
                  )
                )}
                <UsedBy path={path} />
              </Sheet>
            }
          />
        )}
      </section>
    </ProblemsProvider>
  );
}

// What it is drawn on, a tool of the picture (not an option of the block,
// which has no pixels of its own: an observation draws it on those of its
// data): the size of the pixels (x and y, linked unless they differ) or of
// the channels, as drawn or typed, and a menu of what gives it: fine ones
// (to see its shape), or those of an observation (first those that use it)
// or of a dataset of the project (to see it as the model draws it).
function DrawnOn({
  family,
  project,
  path,
  drawn,
  onDrawn,
  used,
  unit,
}: {
  family: Family;
  project: string;
  path: string;
  drawn: Drawn;
  onDrawn: (drawn: Drawn) => void;
  // (the size it is drawn on, as drawn; none before)
  used: Step;
  // (of an LSF, the unit of its channels)
  unit: string;
}) {
  // (x and y kept one, but where those chosen differ)
  const [linked, setLinked] = useState(true);
  const pieces = useProject(project).data?.pieces;
  const references = useReferences(path).data ?? [];
  const users = new Set(references.filter((r) => r.folder === 'observations').map((r) => r.name));
  const observations = pieces?.observations ?? [];
  const { what, of } = UNITS[family];
  const isPsf = family === 'psf';
  const [x, y] =
    drawn.source === 'typed'
      ? [drawn.x, drawn.y]
      : used === null
        ? ['', '']
        : [significant(used[0], 3), significant(used[1] ?? used[0], 3)];
  const usedKey = used?.join();
  useEffect(() => {
    if (drawn.source !== 'typed' && used !== null && used.length === 2 && used[0] !== used[1])
      setLinked(false);
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- as the size changes, not what gives it
  }, [usedKey]);
  // (the entries of a submenu: those of the blocks given; none, said)
  const entries = (source: 'dataset' | 'observation', names: string[]): MenuEntry[] =>
    names.length === 0
      ? [{ label: 'None in the project', disabled: true, onClick: () => {} }]
      : names.map((name) => ({
          label: name,
          description: source === 'observation' && users.has(name) ? 'Uses it' : undefined,
          current: drawn.source === source && drawn.name === name,
          onClick: () => onDrawn({ source, name }),
        }));
  return (
    <>
      <span className="tool-value rs-size">
        {what}
        <SizeField
          value={x}
          label={isPsf ? `${what}, x` : what}
          onChange={(next) => onDrawn({ source: 'typed', x: next, y: linked || !isPsf ? next : y })}
        />
        {isPsf && (
          <>
            <ToolButton
              label={
                linked
                  ? 'x and y are one: click to let them differ'
                  : 'x and y differ: click to keep them one'
              }
              pressed={linked}
              onClick={() => {
                if (!linked && x !== y) onDrawn({ source: 'typed', x, y: x });
                setLinked(!linked);
              }}
            >
              {linked ? <LinkIcon /> : <UnlinkIcon />}
            </ToolButton>
            <SizeField
              value={y}
              label={`${what}, y`}
              onChange={(next) => onDrawn({ source: 'typed', x: linked ? next : x, y: next })}
            />
          </>
        )}
        {isPsf ? '″' : unitText(unit)}
      </span>
      <ToolMenu
        label={`The ${of} it is drawn on`}
        text={drawn.source === 'own' ? 'Fine' : drawn.source === 'typed' ? 'Typed' : drawn.name}
        entries={[
          {
            label: 'Fine',
            description: 'To see its shape',
            current: drawn.source === 'own',
            onClick: () => onDrawn({ source: 'own' }),
          },
          {
            label: 'From an observation',
            entries: entries('observation', [
              ...observations.filter((o) => users.has(o)),
              ...observations.filter((o) => !users.has(o)),
            ]),
          },
          { label: 'From a dataset', entries: entries('dataset', pieces?.datasets ?? []) },
        ]}
      />
    </>
  );
}

// A size of what it is drawn on: typed, or stepped by the wheel over it or
// the arrow keys in it, each step about 5% of it (as those of the sliders
// of widths), to 3 significant digits
function SizeField({
  value,
  label,
  onChange,
}: {
  value: string;
  label: string;
  onChange: (value: string) => void;
}) {
  const field = useRef<HTMLInputElement>(null);
  // (the value and how it changes as they are now, for the listener of the
  // wheel, added once)
  const latest = useRef({ value, onChange });
  latest.current = { value, onChange };
  const step = (by: number) => {
    const now = Number(latest.current.value);
    if (now > 0) latest.current.onChange(String(Number((now * 10 ** (0.02 * by)).toPrecision(3))));
  };
  // (the wheel moves the value, not the page: a listener that is not
  // passive, which React's is)
  useEffect(() => {
    const element = field.current;
    if (!element) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      step(event.deltaY < 0 ? 1 : -1);
    };
    element.addEventListener('wheel', onWheel, { passive: false });
    return () => element.removeEventListener('wheel', onWheel);
  }, []);
  return (
    <input
      ref={field}
      className="sh-num"
      value={value}
      onFocus={(event) => event.currentTarget.select()}
      onChange={(event) => onChange(event.currentTarget.value)}
      onKeyDown={(event) => {
        if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return;
        event.preventDefault();
        step(event.key === 'ArrowUp' ? 1 : -1);
      }}
      inputMode="decimal"
      aria-label={label}
      title={`${label} (the wheel over it changes it)`}
    />
  );
}

// What a response is drawn on of an observation or a dataset of the
// project: the size of its pixels (PSF) or the width of its channels
// (LSF), and the rest of its spectral axis (e.g. '6562.8 Angstrom'), if
// any; whether they are being read, and why they are not known, if they
// are not
type Grid = { step: Step; rest: string | null; pending: boolean; problem: string | null };

// What a response is drawn on of an observation or a dataset (none: of
// none): of an observation, its sampling as the library makes it; of a
// dataset, from the header of the file of its data (of its first map, of
// moment maps), read as the dataset reads it (its rest as the server
// writes it, e.g. '6562.8 Angstrom')
function useGridOf(project: string, family: Family, of: Of | null): Grid {
  const info = useProject(project).data;
  const observation = usePiece(
    of?.source === 'observation' ? blockPath(project, info, 'observations', of.name) : null,
  );
  const options = observation.data as Options | undefined;
  const spectral = objectAt(options ?? {}, 'spectral');
  const sampling = useObservationSampling(project, options);
  const name = of?.source === 'dataset' ? of.name : null;
  const datasetPiece = usePiece(name === null ? null : blockPath(project, info, 'datasets', name));
  const dataset = datasetPiece.data as Options | undefined;
  // (the file of its data, of its first item, as the dataset screen has it;
  // a path of the workspace)
  const datasetKind = useKindInfo(kindOfType(dataset?.type));
  const data =
    datasetKind && dataset
      ? Object.values(draftOfDataset(datasetKind, dataset, project).items)[0]?.files.data
      : undefined;
  // (its spectral axis as the dataset reads it, of its option spectral)
  const axis = objectAt(dataset ?? {}, 'spectral');
  const given = textAt(axis, 'rest');
  const text = (key: string) => textAt(axis, key) ?? undefined;
  const reading: Reading = {
    spectral: {
      rest: given ?? undefined,
      convention: text('convention') as Velocity | undefined,
      kind: text('kind') as SpectralKindOption | undefined,
      unit: text('unit'),
      medium: text('medium') as Medium | undefined,
    },
    dataUnit: null,
  };
  const arrays = useDescription(data?.file ?? null, reading);
  const array =
    (arrays.data ?? []).find((a) => a.name === data?.array || a.index === data?.array) ??
    arrays.data?.[0];
  const pending =
    observation.isLoading || sampling.isLoading || datasetPiece.isLoading || arrays.isLoading;
  if (of === null) return { step: null, rest: null, pending: false, problem: null };
  if (pending) return { step: null, rest: null, pending, problem: `Reading ${name ?? of.name}…` };
  if (of.source === 'observation' && options === undefined)
    return { step: null, rest: null, pending, problem: `Cannot read ${of.name}` };
  // (of an observation, the pixels of its field or its channels)
  if (name === null) {
    const { field = null, channels = null } = sampling.data ?? {};
    const own: Step =
      family === 'psf'
        ? field && [Math.abs(field.step[0]), Math.abs(field.step[1])]
        : channels && [Math.abs(channels.step)];
    const problem =
      own !== null
        ? null
        : sampling.error
          ? `${of.name}: ${problemText(sampling.error.message)}`
          : `${of.name} gives no ${UNITS[family].of}`;
    return { step: own, rest: textAt(spectral, 'rest'), pending: false, problem };
  }
  // (of a PSF, its x and y; of an LSF, the width of its channels)
  const step: Step = array?.step
    ? family === 'psf'
      ? [Math.abs(array.step[0]), Math.abs(array.step[1])]
      : array.step.length === 3
        ? [Math.abs(array.step[2])]
        : null
    : null;
  const problem =
    step !== null
      ? null
      : family === 'lsf' && array && kept(array).length < 3
        ? `${name} has no spectral axis`
        : `The header of ${name} gives no ${UNITS[family].of}${array?.ambiguous_velocity ? ' (its velocities: radio or optical?)' : ''}`;
  return { step, rest: array?.rest ?? given, pending: false, problem };
}

// The unit an LSF of widths of these units is drawn in of its own (not on
// data): that of its widths, of one kind (the first of it; km/s of
// velocities), channels (pix) of widths in pixels alone, or km/s of none
// (e.g. a point); none of widths of kinds that share no axis (e.g.
// Angstrom and km/s)
function ownUnit(widths: LsfWidth[]): string | null {
  const axes = [...new Set(widths.map((width) => width.kind).filter((kind) => kind !== PIXELS))];
  if (axes.length > 1) return null;
  if (axes.length === 0) return widths.length > 0 ? 'pix' : 'km/s';
  return axes[0] === VELOCITY
    ? 'km/s'
    : (widths.find((width) => width.kind === axes[0])?.unit ?? null);
}

type Scale = 'linear' | 'log';

// The values shown on a scale: their fraction of the peak (the library
// makes a response sum to 1, to keep the flux it spreads, which tells
// little of its shape: a fraction of its peak reads at a glance, its half
// at its FWHM, as a radio beam, of a peak of 1, does), or the logarithm of
// it, down to a floor (where they are too, below it or 0, e.g. beyond the
// extent it is drawn out to)
const FLOOR = -5;

function scaled(values: number[], peak: number, scale: Scale): number[] {
  if (!(peak > 0)) return values;
  if (scale === 'linear') return values.map((v) => v / peak);
  return values.map((v) => (v > 0 ? Math.max(FLOOR, Math.log10(v / peak)) : FLOOR));
}

// How far a response is shown: out to the farthest pixel or channel above
// this fraction of its peak (on a log scale, whose point is its faint
// wings, another)
const FAINTEST: Record<Scale, number> = { linear: 1e-3, log: 10 ** FLOOR };

// The values of a scale with a number on it, what its values are, and the
// half of the peak, at which the width of a response is its FWHM
const NUMBERS: Record<Scale, number[]> = { linear: [0, 0.5, 1], log: [-4, -2, 0] };
const VALUES: Record<Scale, string> = {
  linear: 'fraction of the peak',
  log: 'log₁₀ of the fraction of the peak',
};
const HALF: Record<Scale, number> = { linear: 0.5, log: Math.log10(0.5) };
const LIMITS: Record<Scale, [number, number]> = { linear: [0, 1], log: [FLOOR, 0] };

// The response drawn, of its options, under its tools
function Preview({
  family,
  project,
  options,
  step,
  lsf,
  pixels,
  problem,
}: {
  family: Family;
  project: string;
  options: Options;
  step: Step;
  // (of an LSF, how it is drawn)
  lsf: LsfDrawing;
  // (what it is drawn on, chosen; and why that is not known, if it is not)
  pixels: ReactNode;
  problem: string | null;
}) {
  const [scale, setScale] = useState<Scale>('linear');
  return (
    <Picture label={`The ${family.toUpperCase()} drawn`}>
      <ToolBar
        end={
          <Segments
            items={[
              { value: 'linear', label: 'Linear' },
              { value: 'log', label: 'Logarithmic' },
            ]}
            value={scale}
            label="The scale of its values"
            onChange={setScale}
          />
        }
      >
        {pixels}
      </ToolBar>
      {family === 'psf' ? (
        <PsfFigure
          project={project}
          options={options}
          step={step}
          scale={scale}
          problem={problem}
        />
      ) : (
        <LsfFigure project={project} options={options} lsf={lsf} scale={scale} problem={problem} />
      )}
    </Picture>
  );
}

// The name of a figure, and what its values are, or else what is wrong with
// what it is drawn on (problem), or why it is of the last drawing (error)
function FigureName({
  title,
  scale,
  problem,
  error,
}: {
  title: string;
  scale: Scale;
  problem: string | null;
  error: string | null;
}) {
  return (
    <PictureName
      title={title}
      about={
        problem !== null ? (
          <span className="picture-about" data-warn title={problem}>
            {problem}
          </span>
        ) : error !== null ? (
          <BeforeError why={error} />
        ) : (
          VALUES[scale]
        )
      }
    />
  );
}

// In the place of a figure that is not drawn: why
function Undrawn({ error, text }: { error: string | null; text?: string | null }) {
  return (
    <p className={error ? 'error rs-undrawn' : 'note rs-undrawn'}>{error ?? text ?? 'Drawing…'}</p>
  );
}

// The room of a PSF about its map (px): the cuts at its sides, at least and
// at most, the gap between them, and what is under it (the numbers of its
// offsets, its colour bar)
const CUTS = [52, 104];
const GAP = 9;
const UNDER = 50;

// A PSF drawn: its map, as large as its place allows with its cuts along x,
// over it, and y, at its side
function PsfFigure({
  project,
  options,
  step,
  scale,
  problem,
}: {
  project: string;
  options: Options;
  step: Step;
  scale: Scale;
  problem: string | null;
}) {
  const view = usePsfView(project, options, pairOf(step));
  const place = useElementSize();
  // The pixel the cuts go through: under the pointer, or else that clicked
  // (none: the centre), which is kept as its place on the sky (its offset
  // from the centre, arcsec), so that it stays there on other pixels
  const [hover, setHover] = useState<[number, number] | null>(null);
  const [pin, setPin] = useState<[number, number] | null>(null);
  // (the stretch of the colours, by the right button on the map)
  const [stretch, setStretch] = useState<Stretch>(UNSTRETCHED);
  // (Esc lets go of the pixel clicked)
  useEffect(() => {
    if (pin === null) return;
    const onKey = (event: KeyboardEvent) => event.key === 'Escape' && setPin(null);
    // (on the document: window is the window of the map here)
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [pin]);
  const data = useLast(view.data);
  const error = useLastError(view)?.message ?? null;
  const name = (
    <FigureName title="On the sky" scale={scale} problem={problem} error={data ? error : null} />
  );
  if (data === undefined) {
    return (
      <div className="picture-body">
        {name}
        <Undrawn error={error} />
      </div>
    );
  }
  const ny = data.values.length;
  const nx = data.values[0]?.length ?? 0;
  const flat = data.values.flat();
  // (not Math.max(...flat): a large map would overflow the stack)
  const peak = flat.reduce((a, b) => Math.max(a, b), -Infinity);
  const values = Float32Array.from(scaled(flat, peak, scale));
  const range = LIMITS[scale];
  const cx = Math.floor(nx / 2);
  const cy = Math.floor(ny / 2);
  // (shown, a square about its centre, out to its farthest pixel in any
  // direction (e.g. the tips of a thin one, tilted) that is not too faint:
  // a square on the sky, of as many pixels along x and along y as their
  // sizes make it, for pixels that are not square)
  const floor = peak * FAINTEST[scale];
  const [dx, dy] = [Math.abs(data.step[0]), Math.abs(data.step[1])];
  let reach = Math.max(dx, dy);
  data.values.forEach((row, j) =>
    row.forEach(
      (v, i) =>
        v > floor && (reach = Math.max(reach, Math.abs(i - cx) * dx, Math.abs(j - cy) * dy)),
    ),
  );
  const [hx, hy] = [
    Math.min(cx, Math.ceil(reach / dx) + 1),
    Math.min(cy, Math.ceil(reach / dy) + 1),
  ];
  const window: [number, number, number, number] = [
    Math.max(0, cx - hx),
    Math.min(nx - 1, cx + hx),
    Math.max(0, cy - hy),
    Math.min(ny - 1, cy + hy),
  ];
  // (the map as wide and as tall as the window is on the sky, as large as
  // the place leaves it)
  const [skyWidth, skyHeight] = [
    (window[1] - window[0] + 1) * dx,
    (window[3] - window[2] + 1) * dy,
  ];
  const cut = Math.round(Math.min(CUTS[1], Math.max(CUTS[0], 0.16 * place.height)));
  const perArcsec = Math.max(
    0,
    Math.min((place.width - cut - GAP) / skyWidth, (place.height - cut - GAP - UNDER) / skyHeight),
  );
  const [w, h] = [Math.floor(skyWidth * perArcsec), Math.floor(skyHeight * perArcsec)];
  const inside = (p: [number, number] | null) => p !== null && p[0] < nx && p[1] < ny;
  // (the pixel of the place clicked, on these pixels: the nearest)
  const clamp = (i: number, n: number) => Math.min(n - 1, Math.max(0, i));
  const pinned: [number, number] | null =
    pin === null
      ? null
      : [clamp(cx + Math.round(pin[0] / dx), nx), clamp(cy + Math.round(pin[1] / dy), ny)];
  // (the cuts: through the peak always, through the pixel clicked, which
  // stays, and through that under the pointer, which follows it; what is
  // read is of the latter, or else of the former)
  const shownHover = inside(hover) ? hover : null;
  const read = shownHover ?? pinned;
  const rowOf = (j: number) => scaled(data.values[j] ?? [], peak, scale);
  const columnOf = (i: number) =>
    scaled(
      data.values.map((row) => row[i]),
      peak,
      scale,
    );
  const through = (p: [number, number] | null, kind: string) => (p === null ? [] : [{ p, kind }]);
  const cuts = [
    { p: [cx, cy] as [number, number], kind: 'peak' },
    ...through(pinned, 'pinned'),
    ...through(shownHover, 'hover'),
  ];
  const marks = (axis: 0 | 1) =>
    cuts.filter(({ kind }) => kind !== 'peak').map(({ p, kind }) => ({ at: p[axis], kind }));
  // (the offset of a pixel from the centre, arcsec, to a fixed number of
  // decimals)
  const offset = (i: number, c: number, d: number) => {
    const v = (i - c) * d;
    return `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(Math.max(0, 1 - Math.floor(Math.log10(Math.abs(d)) + 1e-9)))}″`;
  };
  // (the contour at half the peak, on the map, and the width at that level
  // of the cuts through the peak, in their units: its FWHM)
  const half = contourPath(data.values, peak / 2);
  const widthOn = (along: number[]): Width | null => {
    const at = widthAt(along, peak / 2);
    return at && { level: HALF[scale], from: at[0], to: at[1] };
  };
  // (round offsets from the centre along an axis of the map, each at its
  // place, a fraction of it; not at its end, where the values of the cut
  // beside it begin)
  const offsets = (first: number, last: number, c: number, d: number, length: number) =>
    ticks((first - 0.5 - c) * d, (last + 0.5 - c) * d, Math.max(2, Math.floor(length / 55)))
      .map((v) => ({ v, at: (v / d + c + 0.5 - first) / (last - first + 1) }))
      .filter(({ at }) => (1 - at) * length > 12);
  return (
    <div className="picture-body" data-stale={error !== null || undefined}>
      {name}
      <div className="psf-place" ref={place.ref}>
        {w > 0 && h > 0 && (
          <div
            className="psf-grid"
            style={{ gridTemplateColumns: `${w}px ${cut}px`, gridTemplateRows: `${cut}px ${h}px` }}
          >
            <CutPlot
              lines={cuts.map(({ p, kind }) => ({ values: rowOf(p[1]), kind }))}
              window={[window[0], window[1]]}
              limits={range}
              size={[w, cut]}
              numbers={NUMBERS[scale]}
              marks={marks(0)}
              width={widthOn(data.values[cy] ?? [])}
              label="The cuts along x"
            />
            <div
              className="psf-map"
              title="A click keeps the cuts through a pixel; another, or Esc, lets it go"
            >
              <MapView
                values={values}
                shape={[ny, nx]}
                range={range}
                window={nx > 1 ? window : null}
                mark={pinned ?? undefined}
                contour={half}
                stretch={stretch}
                onStretch={setStretch}
                onHover={setHover}
                onPick={(px, py) =>
                  setPin(
                    pinned && pinned[0] === px && pinned[1] === py
                      ? null
                      : [(px - cx) * dx, (py - cy) * dy],
                  )
                }
                label="The PSF"
              />
              {half && (
                <span
                  className="fwhm-key"
                  title="The contour at half the peak, and the widths at half the peak of the cuts through it"
                >
                  <i />
                  FWHM
                </span>
              )}
              {offsets(window[0], window[1], cx, data.step[0], w).map(({ v, at }) => (
                <span key={v} className="psf-x" style={{ left: `${at * 100}%` }}>
                  {readable(v, 3)}″
                </span>
              ))}
              {offsets(window[2], window[3], cy, data.step[1], h).map(({ v, at }) => (
                <span key={v} className="psf-y" style={{ bottom: `${at * 100}%` }}>
                  {readable(v, 3)}″
                </span>
              ))}
            </div>
            <CutPlot
              lines={cuts.map(({ p, kind }) => ({ values: columnOf(p[0]), kind }))}
              window={[window[2], window[3]]}
              limits={range}
              size={[cut, h]}
              numbers={NUMBERS[scale]}
              marks={marks(1)}
              width={widthOn(data.values.map((row) => row[cx]))}
              vertical
              label="The cuts along y"
            />
            <ColourBar
              range={range}
              diverging={false}
              unit=""
              stretch={stretch}
              onReset={() => setStretch(UNSTRETCHED)}
            />
          </div>
        )}
        {read !== null && (
          <InPlace name="readout">
            x {offset(read[0], cx, data.step[0])} · y {offset(read[1], cy, data.step[1])} ·{' '}
            {fractionText(data.values[read[1]]?.[read[0]] ?? 0, peak, scale)}
          </InPlace>
        )}
      </div>
    </div>
  );
}

// A value of a response in words, of its peak, on a scale
function fractionText(value: number, peak: number, scale: Scale): string {
  const fraction = peak > 0 ? value / peak : 0;
  if (scale === 'linear') return `${fraction.toFixed(4)} of the peak`;
  return fraction > 10 ** FLOOR
    ? `10^${Math.log10(fraction).toFixed(2)} of the peak`
    : `below 10^${FLOOR} of the peak`;
}

// The fewest channels an LSF is shown across: one of fewer (e.g. narrower
// than a channel, all its light in one) amid empty ones, as the spike it is
const FEWEST = 11;

// An LSF drawn, about its centre, on channels of a width in a unit, with
// its width at half its peak (its FWHM), where it was measured (none:
// narrower than a channel); not drawn, why, where it would be
function LsfFigure({
  project,
  options,
  lsf,
  scale,
  problem,
}: {
  project: string;
  options: Options;
  lsf: LsfDrawing;
  scale: Scale;
  problem: string | null;
}) {
  const view = useLsfView(project, options, lsf.at, lsf.drawable);
  const last = useLast(lsf.drawable ? view.data : undefined);
  const data = lsf.wanting === null ? last : undefined;
  const error = lsf.error ?? (lsf.drawable ? (view.error?.message ?? null) : null);
  return (
    <div className="picture-body" data-stale={error !== null || undefined}>
      <FigureName
        title="Along the spectrum"
        scale={scale}
        problem={problem}
        error={data ? error : null}
      />
      {data ? <LsfPlot {...data} scale={scale} /> : <Undrawn error={error} text={lsf.wanting} />}
    </div>
  );
}

function LsfPlot({
  values: drawn,
  step,
  fwhm,
  unit,
  scale,
}: {
  values: number[];
  step: number;
  fwhm: number | null;
  unit: string;
  scale: Scale;
}) {
  const empty = Array<number>(Math.max(0, Math.ceil((FEWEST - drawn.length) / 2))).fill(0);
  const values = [...empty, ...drawn, ...empty];
  const centre = Math.floor(values.length / 2);
  const peak = Math.max(...values);
  // (shown out to its farthest channel that is not too faint)
  const reach = values.reduce(
    (most, v, i) => (v > peak * FAINTEST[scale] ? Math.max(most, Math.abs(i - centre)) : most),
    Math.floor(FEWEST / 2),
  );
  const width = fwhm === null ? null : widthAt(values, peak / 2);
  return (
    <SpectrumPlot
      values={scaled(values, peak, scale)}
      spectral={values.map((_, i) => (i - centre) * step)}
      unit={unitText(unit)}
      channel={null}
      window={[Math.max(0, centre - reach - 1), Math.min(values.length - 1, centre + reach + 1)]}
      limits={LIMITS[scale]}
      zero={scale === 'linear'}
      width={
        fwhm !== null && width
          ? {
              level: HALF[scale],
              from: width[0],
              to: width[1],
              label: `FWHM ${significant(fwhm, 3)} ${unitText(unit)}`,
            }
          : null
      }
    />
  );
}

// ---------------------------------------------------------------------
// What it amounts to

// The resolution of a PSF: its widths along its axes, and the area of its
// beam
function PsfProperties({
  project,
  options,
  step,
}: {
  project: string;
  options: Options;
  step: Step;
}) {
  const data = usePsfView(project, options, pairOf(step)).data;
  // (none from a server older than its measure: that of its beam)
  const [major, minor, angle] = (data?.axes ??
    (data?.fwhm == null ? [] : [data.fwhm, data.fwhm, null])) as [
    number?,
    number?,
    (number | null)?,
  ];
  const isRound = angle == null;
  return (
    <Section id="psf-resolution" title="Resolution">
      <Fact title="FWHM" about="The full width at half maximum, along the major and the minor axes">
        {data === undefined
          ? '—'
          : major === undefined || minor === undefined
            ? 'none (a point)'
            : isRound
              ? `${significant(major, 3)}″, round`
              : `${significant(major, 3)}″ × ${significant(minor, 3)}″`}
      </Fact>
      {!isRound && (
        <Fact
          title="Major axis"
          about="The position angle of the major axis"
        >{`${readable(angle, 3)}°, east of north`}</Fact>
      )}
      <Fact
        title="Beam area"
        about="The area under the PSF when its peak is 1 (its solid angle): it converts data in Jy/beam, as radio data are, to flux per arcsec²"
      >
        {data === undefined
          ? '—'
          : data.beam_area === null
            ? 'none'
            : `${significant(data.beam_area, 4)} arcsec²`}
      </Fact>
    </Section>
  );
}

// The resolution of an LSF, of it alone (not as it is drawn): its widths
// as given, exactly, in their unit (but of a Hanning smoothing or widths in
// pixels on an axis not of channels, of the channels of the data); and in
// velocity, where they are not in km/s or are of channels (see InVelocity).
// Of a width in km/s of no channels (or one not known yet), the one group.
function LsfProperties({
  project,
  path,
  options,
  units,
}: {
  project: string;
  path: string;
  options: Options;
  units: LsfUnits;
}) {
  const asGiven = units.own !== null && (!units.channels || units.own === 'pix');
  const inVelocity = units.rest !== null || units.channels;
  const given = useLsfView(
    project,
    options,
    { step: null, rest: null, unit: units.own === 'km/s' ? null : units.own, channel: null },
    asGiven && units.known,
  ).data;
  const both = asGiven && inVelocity;
  return (
    <Section id="lsf-resolution" title="Resolution">
      {both && <h3 className="sh-caption">As given</h3>}
      {(asGiven || !inVelocity) && (
        <Widths view={asGiven ? given : undefined} resolving={!inVelocity} />
      )}
      {both && <h3 className="sh-caption">In velocity</h3>}
      {inVelocity && <InVelocity project={project} path={path} options={options} units={units} />}
    </Section>
  );
}

// The widths of an LSF in km/s, as data take them, and the resolving power
// there, at what an observation or a dataset of the project gives (as it
// draws it, see useGridOf) or what is typed: the rest of a line, for widths
// of wavelength or frequency, and the width of the channels, for those of
// channels; of what it needs not given, none. A calculator, which changes
// nothing else.
function InVelocity({
  project,
  path,
  options,
  units,
}: {
  project: string;
  path: string;
  options: Options;
  units: LsfUnits;
}) {
  // (what gives them; none: they are typed)
  const [of, setOf] = useState<Of | null>(null);
  const [typedRest, setTypedRest] = useState<string | undefined>(undefined);
  const [typedChannel, setTypedChannel] = useState<number | undefined>(undefined);
  const typing = useQuantity(
    typedRest,
    units.rest?.kinds ?? {},
    setTypedRest,
    units.rest ? [units.rest.unit] : [],
  );
  const pieces = useProject(project).data?.pieces;
  const references = useReferences(path).data ?? [];
  const users = new Set(references.filter((r) => r.folder === 'observations').map((r) => r.name));
  const observations = pieces?.observations ?? [];
  const entries = (section: string, source: Of['source'], names: string[]): MenuEntry[] =>
    names.length === 0
      ? []
      : [
          { section },
          ...names.map((name) => ({
            label: name,
            current: of?.source === source && of.name === name,
            onClick: () => setOf({ source, name }),
          })),
        ];
  const grid = useGridOf(project, 'lsf', of);
  // (typed, as it settles)
  const [settledRest] = useDebouncedValue(typedRest, 120);
  const [settledChannel] = useDebouncedValue(typedChannel, 120);
  const rest = units.rest === null ? null : of !== null ? grid.rest : (settledRest ?? null);
  const channel = !units.channels
    ? null
    : of !== null
      ? widthOf(grid.step)
      : (settledChannel ?? null);
  const ready = (units.rest === null || rest !== null) && (!units.channels || channel !== null);
  const view = useLsfView(
    project,
    options,
    { step: null, rest, unit: null, channel },
    ready && units.known,
  );
  // (what the observation or the dataset does not give, said in place of
  // its widths, as an error is)
  const lacks =
    of === null || grid.pending
      ? []
      : [
          ...(units.rest !== null && rest === null ? ['no rest of a line'] : []),
          ...(units.channels && channel === null ? ['no channels'] : []),
        ];
  const why =
    lacks.length > 0
      ? `${of?.name} gives ${lacks.join(' and ')}`
      : ready
        ? (view.error?.message ?? null)
        : null;
  const [givenRest, givenUnit] = splitQuantity(of !== null ? (rest ?? '') : '');
  return (
    <>
      <Row
        title="At"
        titleProps={{ title: 'What gives what its widths need to be in km/s' }}
        box={
          <ChoiceBox
            label="What gives what its widths need to be in km/s"
            text={of?.name ?? 'Custom'}
            entries={[
              { label: 'Custom', current: of === null, onClick: () => setOf(null) },
              ...entries(
                'Observations that use it',
                'observation',
                observations.filter((o) => users.has(o)),
              ),
              ...entries(
                users.size > 0 ? 'Other observations' : 'Observations',
                'observation',
                observations.filter((o) => !users.has(o)),
              ),
              ...entries('Datasets', 'dataset', pieces?.datasets ?? []),
            ]}
          />
        }
      />
      {units.rest !== null && (
        <Row
          title="Rest"
          titleProps={{
            title: 'The rest of a line: its widths of wavelength or frequency span km/s by it',
          }}
          unit={
            of === null ? (
              <UnitMenu
                label="The unit of the rest"
                unit={typing.unit}
                kinds={units.rest.kinds}
                onChange={typing.setUnit}
              />
            ) : (
              unitText(givenUnit)
            )
          }
          box={
            <NumberInput
              value={of === null ? typing.number : givenRest === '' ? undefined : Number(givenRest)}
              label="The rest of a line"
              placeholder={of === null ? 'value' : 'none'}
              disabled={of !== null}
              onChange={typing.setNumber}
              onClear={() => typing.setNumber(undefined)}
            />
          }
        />
      )}
      {units.channels && (
        <Row
          title="Channel width"
          titleProps={{
            title:
              'The width of the channels of the data: its widths in pixels and its Hanning smoothing are of them',
          }}
          unit="km/s"
          box={
            <NumberInput
              value={of === null ? typedChannel : (channel ?? undefined)}
              label="The width of the channels of the data"
              placeholder={of === null ? 'value' : 'none'}
              valid={(width) => width > 0}
              allowed="above 0"
              disabled={of !== null}
              onChange={setTypedChannel}
              onClear={() => setTypedChannel(undefined)}
            />
          }
        />
      )}
      <Widths view={ready && !view.error ? view.data : undefined} resolving why={why} />
    </>
  );
}

// The widths of an LSF drawn: its FWHM and the σ of a Gaussian of it, in
// the unit it is drawn in, and the resolving power of a spectrograph of
// it, of widths in km/s (resolving). Each row is there whether its value is
// known or not (—), so that nothing moves as they come; why they cannot
// be, if given, in place of the FWHM.
function Widths({
  view,
  resolving,
  why,
}: {
  view: { fwhm: number | null; unit: string } | undefined;
  resolving: boolean;
  why?: string | null;
}) {
  const fwhm = why ? null : (view?.fwhm ?? null);
  const unit = unitText(view?.unit);
  return (
    <>
      <Fact title="FWHM" about="The full width at half maximum">
        {why ??
          (view === undefined
            ? '—'
            : fwhm === null
              ? 'narrower than a channel'
              : `${significant(fwhm, 3)} ${unit}`)}
      </Fact>
      <Fact title="σ" about="The σ of a Gaussian of the same FWHM">
        {fwhm === null ? '—' : `${significant(fwhm / (2 * Math.sqrt(2 * Math.log(2))), 3)} ${unit}`}
      </Fact>
      {resolving && (
        <Fact title="R" about="The resolving power of a spectrograph of this LSF: λ/Δλ = c/FWHM">
          {fwhm === null ? '—' : grouped(LIGHT / fwhm)}
        </Fact>
      )}
    </>
  );
}
