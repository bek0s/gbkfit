// The picture of an observation: a galaxy as this observation sees it (its
// model on the pixels of the observation, through its instrument; no data)
// beside the same galaxy before the observation (as it is, of no
// instrument), of one size, over one field: that of the observation, or a
// zoom of it about its centre; their colours are on one scale, under both,
// unless they do not compare (their light, of units of their own, or a
// galaxy out of the field), a bar each then. The galaxy is a test galaxy
// (see testGalaxy) of a few knobs, or any galaxy of the project; a drag in
// its view moves it, in both views (only for the picture, not saved). Its
// tabs are the light, the velocity and the dispersion; its tools the PSF
// to scale, the pixels and the noise, or not, and the field. A click on a
// pixel of a cube shows its spectrum, with the LSF to scale. Of a slit, the
// spectra along it (see SlitPlane), the slit over the galaxy, and the
// spectrum of a position clicked; of data in regions (fibres, bins), each
// region in the colour of what it sees, its lines over the galaxy, and the
// spectrum of a region clicked. What the library notes as it makes the
// picture is given to the screen, which counts it with the problems. The
// picture keeps its last state while the next is made, or while the
// observation or the galaxy cannot be drawn: then dimmed, why beside its
// name (so that nothing moves or flashes, and nothing old passes for new).
// Of a kind it does not draw, it is a note alone.
import { useDebouncedValue } from '@mantine/hooks';
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { lineShown, MOMENTS_SNR, unitOfMoment } from '@/entities/dataset/moments';
import { pixelsOf } from '@/entities/evaluation/items';
import { useEvaluation, useView, type Evaluated } from '@/entities/evaluation/queries';
import type { Options } from '@/entities/library/schema';
import type { Ellipse } from '@/entities/observation/observationOptions';
import {
  finerFrame,
  inRegionsOf,
  linesOf,
  momentsOfRegions,
  noiseOfRegions,
  onPixels,
  placeInPicture,
  regionName,
  regionOr,
  type InRegions,
} from '@/entities/observation/regions';
import { slitOutline, slitSpectra } from '@/entities/observation/slit';
import {
  knobSpans,
  seesLines,
  startKnobs,
  testGalaxy,
  type TestKnobs,
} from '@/entities/observation/testGalaxy';
import { usePiece } from '@/entities/piece/queries';
import { useProject } from '@/entities/project/queries';
import { placeIn, valueIn } from '@/features/parameters/ParamRow';
import { LinePick } from '@/features/viewers/LinePick';
import type { EvaluatedItem, MomentName, Placement } from '@/shared/api/contract';
import { useGalaxyRender, type ObservationSampling } from '@/shared/api/queries';
import { readable, significant } from '@/shared/lib/format';
import { frameAbout, nextField, offsetText, skyFrameOf, skyOf } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import { useLast } from '@/shared/lib/useLast';
import { ColourBar } from '@/shared/map/ColourBar';
import { robustRange } from '@/shared/map/range';
import { useStretch } from '@/shared/map/stretch';
import { PlotKey } from '@/shared/plot/PlotKey';
import { SpectrumPlace, SpectrumPlot } from '@/shared/plot/SpectrumPlot';
import { Button } from '@/shared/ui/button/Button';
import { Checkbox } from '@/shared/ui/field/Checkbox';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { Slider } from '@/shared/ui/field/Slider';
import { Fact, Row, RowActions } from '@/shared/ui/sheet/Row';
import { Empty } from '@/shared/ui/state/Empty';
import { Note } from '@/shared/ui/state/Note';
import { useProblemList } from '@/shared/ui/state/ProblemsProvider';
import { BeforeError, FigureTitle, Remark } from '@/shared/ui/view/FigureTitle';
import { Picture, PictureBody } from '@/shared/ui/view/Picture';
import { FieldTool, ToolBar, ToolMenu } from '@/shared/ui/view/ToolBar';
import { ViewTabs } from '@/shared/ui/view/ViewTabs';
import styles from './ObservationPicture.module.css';
import { mapRange, SkyPlane, type SkyMap } from './Planes';
import { SlitPlane } from './SlitPlane';

type Quantity = 'intensity' | 'velocity' | 'dispersion';

const QUANTITIES: { value: Quantity; label: string }[] = [
  { value: 'intensity', label: 'Intensity' },
  { value: 'velocity', label: 'Velocity' },
  { value: 'dispersion', label: 'Dispersion' },
];

// The knobs of the test galaxy, each a number and a slider: what it is,
// its unit, and the values it can take
const KNOBS: {
  key: keyof TestKnobs;
  title: string;
  unit: string;
  valid: (value: number) => boolean;
  allowed: string;
}[] = [
  {
    key: 'inclination',
    title: 'Inclination',
    unit: '°',
    valid: (v) => v >= 0 && v <= 90,
    allowed: '0 to 90',
  },
  { key: 'angle', title: 'Position angle', unit: '°', valid: Number.isFinite, allowed: 'a number' },
  {
    key: 'size',
    title: 'Size',
    unit: '″',
    valid: (v) => Number.isFinite(v) && v > 0,
    allowed: 'above 0',
  },
  {
    key: 'rotation',
    title: 'Rotation',
    unit: 'km/s',
    valid: (v) => Number.isFinite(v) && v >= 0,
    allowed: '0 or more',
  },
];

// The kinds of observations the picture draws (on a grid of pixels, along
// a slit, in regions), those with spectra, and the names of the maps of
// each quantity: of the moments of a cube (see the server's
// /views/moments), and of the items of moment maps
const DRAWN = [
  'pixel_spectra',
  'pixel_moments',
  'pixel_brightness',
  'slit_spectra',
  'region_spectra',
  'region_moments',
];
const SPECTRA = ['pixel_spectra', 'slit_spectra', 'region_spectra'];
const MOMENT_OF: Record<Quantity, MomentName> = {
  intensity: 'moment0',
  velocity: 'moment1',
  dispersion: 'moment2',
};

// The pixels across the view of the galaxy before the observation
const GALAXY_PIXELS = 200;

// The light below this fraction of the brightest pixel has no velocity
// nor dispersion shown (the light of a model has no edge: e.g. that of an
// exponential disk reaches beyond its last ring)
const FAINT = 0.01;

// The same of regions, which are of any size, and so of any light: what is
// below it is the rounding of a galaxy that is not in them
const ROUNDING = 1e-5;

// (as the edits and the knobs settle, ms; a render that takes longer
// than SLOW_MS is said to be under way)
const SETTLE_MS = 150;
const SLOW_MS = 1000;

export function ObservationPicture({
  project,
  options,
  canDraw,
  pair,
  unsampled,
  kindTitle,
  sampling,
  hasPsf,
  psf,
  lsf,
  hasNoise,
  galaxies,
  onNotes,
  onOpenGalaxy,
}: {
  project: string;
  // The observation as edited, and whether it can be drawn (none of its
  // problems is an error; null: not known yet, as its problems come), and
  // the title of its kind
  options: Options;
  canDraw: boolean | null;
  // Of one that takes its sampling from the data of a fit: the dataset it
  // is drawn on, and the fit that pairs them; and why it has none, if so
  pair: { setup: string; dataset: string } | null;
  unsampled: string | null;
  kindTitle: string;
  sampling: ObservationSampling | undefined;
  // Whether it has a PSF, and its PSF, and its LSF on channels of its own
  // width (km/s), as the server draws them (null: not drawn, e.g. hidden);
  // whether its mock data have a noise
  hasPsf: boolean;
  psf: Ellipse | null;
  lsf: Lsf | null;
  hasNoise: boolean;
  // The galaxies of the project, and what opens one
  galaxies: string[];
  onOpenGalaxy: (name: string) => void;
  // What takes the notes of the library on the picture
  onNotes: (notes: string[]) => void;
}) {
  const type = String(options.type ?? '');
  const drawn = DRAWN.includes(type);
  // (the last field and channels known: kept while the observation has a
  // problem, so that the picture keeps its field)
  const field = useLast(useMemo(() => fieldOf(sampling), [sampling])) ?? null;
  const slit = useLast(sampling?.slit ?? undefined) ?? null;
  const inRegions = useLast(useMemo(() => inRegionsOf(sampling), [sampling])) ?? null;
  const channels = useLast(sampling?.channels ?? undefined) ?? null;
  const fieldWidth = field ? Math.max(field.size[0], field.size[1]) : null;
  const [quantity, setQuantity] = useState<Quantity>('velocity');
  const [line, setLine] = useState<string | null>(null);
  const [showPsf, setShowPsf] = useState(true);
  const [showPixels, setShowPixels] = useState(true);
  // (of an observation with a noise: as it would measure the galaxy, once)
  const [showNoise, setShowNoise] = useState(true);
  const noisy = hasNoise && showNoise;
  const [picked, setPicked] = useState<string | null>(null);
  const [knobs, setKnobs] = useState<TestKnobs | null>(null);
  const [zoom, setZoom] = useState<number | null>(null);
  const [pixel, setPixel] = useState<[number, number] | null>(null);
  // (how far the galaxy is dragged from where it is: from the centre of
  // the field, the test galaxy; from the centre its parameters give, a
  // galaxy of the project; x, y, arcsec)
  const [shift, setShift] = useState<[number, number] | null>(null);
  const [dx, dy] = shift ?? [0, 0];
  // (the knobs as the picture opens, of the field, once it is known)
  useEffect(() => {
    if (knobs === null && fieldWidth !== null) setKnobs(startKnobs(fieldWidth, slit?.angle));
  }, [knobs, fieldWidth, slit]);
  const width = zoom ?? fieldWidth ?? 100;
  // (a quantity an image has not: its light)
  const shownQuantity: Quantity = type === 'pixel_brightness' ? 'intensity' : quantity;

  // The galaxy: the test galaxy, at the centre of the field, its systemic
  // velocity at the centre of the channels; or a galaxy of the project,
  // and its parameters as its params block gives them
  const lines = seesLines(options);
  const piece = usePiece(project, 'galaxies', picked).data;
  const withValues = useProject(project).data?.names.params ?? [];
  const galaxy = useMemo(() => {
    if (picked === null) {
      if (!field || !knobs) return null;
      const vsys = channels ? (channels.first + channels.last) / 2 : 0;
      return {
        ...testGalaxy(knobs, [field.centre[0] + dx, field.centre[1] + dy], vsys, lines),
        label: 'test',
      };
    }
    return piece ? { options: piece.content, properties: piece.values ?? {}, label: picked } : null;
  }, [picked, field, knobs, channels, lines, piece, dx, dy]);

  // What the views are of, as they settle: the galaxy, the observation,
  // and how far a galaxy of the project is dragged (the server moves it)
  const [askedKey] = useDebouncedValue(
    JSON.stringify({ galaxy, options, canDraw, moved: picked === null ? null : shift }),
    SETTLE_MS,
  );
  const asked = useMemo(
    () =>
      JSON.parse(askedKey) as {
        galaxy: typeof galaxy;
        options: Options;
        canDraw: boolean | null;
        moved: [number, number] | null;
      },
    [askedKey],
  );
  const observed = useEvaluation(
    asked.galaxy && asked.canDraw === true && DRAWN.includes(String(asked.options.type))
      ? {
          kind: 'galaxy-through',
          project,
          content: asked.galaxy.options,
          values: asked.galaxy.properties,
          title: asked.galaxy.label,
          observation: asked.options,
          dataset: null,
          shift: asked.moved ?? [0, 0],
          with_mock: noisy,
        }
      : null,
  );
  // (whether it could be drawn, as last known; and the fields of the
  // errors that keep it from being drawn)
  const couldDraw = useLast(canDraw ?? undefined) ?? true;
  const needed = [
    ...new Map(
      useProblemList()
        .filter((p) => p.problem.severity === 'error' && p.label)
        .map((p) => [p.label, p]),
    ).values(),
  ];
  // (the last galaxy observed as it is)
  const lastObserved = useLast(observed.isPlaceholderData ? undefined : observed.data);
  const spectra = useSpectra(observed.data, noisy);
  const maps = useObservedMaps(observed.data, noisy, shownQuantity, line, inRegions, spectra);
  const lastMap = useLast(maps.map);
  const mainMap = maps.lacking ? undefined : lastMap;
  const cube = maps.cube;

  // The galaxy before the observation, over the same field as the main
  // view: the test galaxy, moved itself; a galaxy of the project as its
  // parameters place it, the field moved the other way
  const back = picked === null ? [0, 0] : (asked.moved ?? [0, 0]);
  const renderField = field
    ? { width, centre: [field.centre[0] - back[0], field.centre[1] - back[1]] as [number, number] }
    : null;
  // (where the galaxy is without the drag, and with it, which a drag in
  // its view sets: the test galaxy at the centre of the field; a galaxy
  // of the project where its parameters place it, once known)
  const placed =
    lastObserved && nameOf(lastObserved) === picked && lastObserved.placement?.centre
      ? lastObserved.placement.centre
      : null;
  const home: [number, number] | null =
    picked === null
      ? field
        ? [field.centre[0], field.centre[1]]
        : null
      : placed
        ? [placed[0] - lastObserved!.shift[0], placed[1] - lastObserved!.shift[1]]
        : null;
  const galaxyCentre: [number, number] | null = home ? [home[0] + dx, home[1] + dy] : null;
  const drag = (at: [number, number]) => home && setShift([at[0] - home[0], at[1] - home[1]]);
  const render = useGalaxyRender(
    project,
    drawn && asked.galaxy && renderField ? asked.galaxy.options : undefined,
    asked.galaxy?.properties ?? {},
    'sky',
    GALAXY_PIXELS,
    renderField,
  );
  const [originX, originY] = field?.centre ?? [0, 0];
  const galaxyMap = useLast(
    useMemo(
      () => galaxyMapOf(render.data, shownQuantity, [originX, originY]),
      [render.data, shownQuantity, originX, originY],
    ),
  );
  // (the velocities and dispersions of both views in the colours of the
  // main one, to compare them, of a galaxy in the field; of regions, which
  // can be a few, in those of both)
  const inField = lastObserved?.placement?.is_in_field === true;
  const sharedRange = useMemo(
    () =>
      drawn && inField && shownQuantity !== 'intensity'
        ? inRegions
          ? rangeOfBoth(mapRange(mainMap), mapRange(galaxyMap))
          : mapRange(mainMap)
        : null,
    [drawn, inField, shownQuantity, inRegions, mainMap, galaxyMap],
  );

  // The spectra along a slit; and the lines of a slit or of regions, over
  // the galaxy, and over the regions
  const isSlit = type === 'slit_spectra';
  const alongSlit = useLast(
    useMemo(
      () => (isSlit && slit ? slitSpectra(spectra, slit) : undefined),
      [isSlit, slit, spectra],
    ),
  );
  const slitRange = useMemo(() => lightRange(alongSlit?.values), [alongSlit]);
  const slitColours = useStretch('slit');
  const frame = lastMap?.frame;
  const outlines = useMemo(() => {
    if (isSlit) return { galaxy: slit ? slitOutline(slit) : '' };
    if (!inRegions || !field || !frame) return null;
    const { pixels } = inRegions;
    const about = field.centre;
    const onSky = ([x, y]: [number, number]): [number, number] =>
      skyOf([x - 0.5, y - 0.5], frame).map((v, i) => v - about[i]) as [number, number];
    return {
      galaxy: linesOf(inRegions, null, onSky),
      regions: linesOf(inRegions, null, placeInPicture(pixels, frame)),
    };
  }, [isSlit, slit, inRegions, field, frame]);

  // The spectrum of the pixel picked (by default, the middle one)
  const [nx, ny] = cube ? pixelsOf(cube) : [0, 0];
  const at: [number, number] | null = cube
    ? pixel && pixel[0] < nx && pixel[1] < ny
      ? pixel
      : [Math.floor((nx - 1) / 2), Math.floor((ny - 1) / 2)]
    : null;
  const spectrum = useView(at && observed.data ? observed.data : null, {
    view: 'spectra',
    item: cube?.name ?? null,
    kinds: [maps.kind],
    region: { kind: 'pixel', x: at?.[0] ?? 0, y: at?.[1] ?? 0 },
  }).data;
  const ofPixel = spectrum?.of[maps.kind];
  // (of a position of a slit, or of a region)
  const place = isSlit
    ? middleOr(pixel?.[0], alongSlit?.positions.length ?? 0)
    : inRegions
      ? regionOr(pixel, inRegions)
      : null;
  const strip = useLast(
    cube
      ? ofPixel && spectrum.answer.spectral_axis
        ? {
            values: ofPixel.values,
            velocities: spectrum.answer.spectral_axis.values,
            of: at && `of pixel ${at[0]}, ${at[1]}`,
            pixel: at,
          }
        : undefined
      : spectra && place !== null
        ? {
            values: spectrumOf(spectra, place),
            velocities: spectra.velocities,
            of: isSlit
              ? alongSlit && `at ${readable(alongSlit.positions[place], 3)}″ along the slit`
              : `of region ${place + 1}`,
            pixel: null,
          }
        : undefined,
  );
  // Why the main view is not the galaxy through the observation as it is:
  // a problem of the observation, or of the galaxy (the last picture,
  // dimmed: stale), or a render that takes long (not one of a moment,
  // which would flash)
  const slow = useLater(observed.isFetching || maps.pending, SLOW_MS);
  const of =
    asked.galaxy?.label === 'test' ? 'the test galaxy' : (asked.galaxy?.label ?? 'the galaxy');
  const failed = observed.isError ? `${of}: ${observed.error.message}` : null;
  const stale = !couldDraw || failed !== null;
  const note: { text: string; bad: boolean } | null = !couldDraw
    ? { text: unsampled ?? 'The observation has an error', bad: unsampled === null }
    : failed
      ? { text: failed, bad: true }
      : slow
        ? { text: (isSlit ? alongSlit : mainMap) ? 'drawing the next…' : 'drawing…', bad: false }
        : maps.lacking
          ? { text: `no ${shownQuantity} among its moments`, bad: false }
          : null;
  const galaxyStale = render.isError || failed !== null;
  // (what the picture says of the observation and the galaxy, if it is of
  // them as they are)
  const fresh =
    !stale && lastObserved && nameOf(lastObserved) === asked.galaxy?.label
      ? lastObserved
      : undefined;
  const outside = fresh?.placement ? outsideText(fresh.placement) : null;
  const notesKey = JSON.stringify(fresh?.problems.map(({ message }) => message) ?? []);
  useEffect(() => onNotes(JSON.parse(notesKey) as string[]), [notesKey, onNotes]);
  useEffect(() => () => onNotes([]), [onNotes]);

  // (a galaxy picked, where it is, undragged)
  const pick = (name: string | null) => {
    setPicked(name);
    setShift(null);
  };
  const spans = knobSpans(fieldWidth);
  const setKnob = (key: keyof TestKnobs, value: number) =>
    setKnobs((k) => (k ? { ...k, [key]: value } : k));

  if (!drawn) return <Nothing title={`No picture of ${kindTitle.toLowerCase()} yet`} />;
  // (nothing drawn yet, and nothing to draw: what the observation needs,
  // each leading to its field)
  const main = isSlit ? alongSlit : mainMap;
  if (!main && (!couldDraw || !field)) {
    const isReading = couldDraw && sampling === undefined;
    return (
      <Nothing title={isReading ? 'Reading the observation…' : 'Nothing to draw yet'}>
        {needed.length > 0 ? (
          <div className={styles.needs}>
            {needed.map(({ label, lead }) => (
              <Button key={label} bad onClick={lead}>
                {label}
              </Button>
            ))}
          </div>
        ) : (
          unsampled && <Note>{unsampled}</Note>
        )}
      </Nothing>
    );
  }
  const spectral = SPECTRA.includes(type);
  const mainRange = sharedRange ?? mapRange(mainMap);
  const galaxyRange = sharedRange ?? mapRange(galaxyMap);
  const sizeText = isSlit
    ? `${alongSlit?.positions.length ?? 0} positions`
    : inRegions
      ? `${inRegions.count} region${inRegions.count === 1 ? '' : 's'}`
      : field?.pixels
        ? `${field.pixels[0]} × ${field.pixels[1]} pixels`
        : '';
  const seenText = sizeText && pair ? `${sizeText} of ${pair.dataset}` : sizeText;
  const mainAbout =
    note?.bad && main ? (
      <BeforeError why={note.text} />
    ) : note ? (
      <Remark tone={note.bad ? 'bad' : undefined} more={note.text}>
        {note.text}
      </Remark>
    ) : (
      <span title={pair ? `The dataset that the fit ${pair.setup} pairs it with` : undefined}>
        {seenText}
      </span>
    );
  return (
    <Picture label="The galaxy as observed">
      <ViewTabs
        label="What the maps show"
        items={type === 'pixel_brightness' ? QUANTITIES.slice(0, 1) : QUANTITIES}
        value={shownQuantity}
        onChange={setQuantity}
      />
      <ToolBar
        end={
          <FieldTool
            text={`${significant(width, 3)}″`}
            whole="The field of the observation"
            inNarrow="steps"
            onWider={() => setZoom(nextField(width, true))}
            onNarrower={() => setZoom(nextField(width, false))}
            onWhole={zoom === null ? undefined : () => setZoom(null)}
          />
        }
      >
        {hasPsf && !isSlit && (
          <Checkbox
            checked={showPsf}
            label="PSF"
            title="The PSF to scale"
            disabled={psf === null}
            onChange={setShowPsf}
          />
        )}
        {!isSlit && !inRegions && (
          <Checkbox
            checked={showPixels}
            label="Pixels"
            title="The pixels as they are, and their lines"
            onChange={setShowPixels}
          />
        )}
        {hasNoise && (
          <Checkbox
            checked={showNoise}
            label="Noise"
            title="The noise of the observation, drawn once: the maps are then of the signal above it"
            onChange={setShowNoise}
          />
        )}
        <LinePick lines={observed.data?.lines ?? []} chosen={line} onChoose={setLine} />
      </ToolBar>
      <PictureBody className={styles.body}>
        <div className={styles.pictures}>
          {isSlit ? (
            <div data-stale={stale || undefined}>
              <SlitPlane
                spectra={alongSlit}
                range={slitRange}
                colours={slitColours}
                about={mainAbout}
                picked={place}
                onPick={(position) => setPixel([position, 0])}
              />
            </div>
          ) : (
            <figure data-stale={stale || undefined}>
              <FigureTitle title="As observed" about={mainAbout} />
              <SkyPlane
                map={mainMap}
                range={mainRange}
                width={width}
                psf={showPsf ? psf : null}
                sharp={showPixels || inRegions !== null}
                grid={showPixels && !inRegions}
                nameOf={
                  inRegions ? (at) => regionName(at, inRegions) : ([x, y]) => `Pixel ${x}, ${y}`
                }
                compass
                picked={cube ? (strip?.pixel ?? at) : null}
                onPick={spectral ? setPixel : undefined}
                outline={outlines?.regions}
                marked={
                  spectral && inRegions && place !== null && frame
                    ? linesOf(inRegions, place, placeInPicture(inRegions.pixels, frame))
                    : undefined
                }
              />
            </figure>
          )}
          <figure data-stale={galaxyStale || undefined}>
            <FigureTitle
              title={picked ?? 'The galaxy'}
              about={
                <Remark tone={outside !== null ? 'warn' : undefined}>
                  {outside ?? 'before the observation'}
                </Remark>
              }
            />
            <SkyPlane
              map={galaxyMap}
              range={galaxyRange}
              width={width}
              origin={field ? [field.centre[0], field.centre[1]] : undefined}
              compass={isSlit}
              centre={galaxyCentre}
              onCentre={home ? drag : undefined}
              outline={outlines?.galaxy}
            />
          </figure>
          {isSlit ? (
            <div className={styles.bar}>
              {alongSlit && (
                <ColourBar range={slitRange} unit={unitText(alongSlit.unit)} {...slitColours} />
              )}
            </div>
          ) : (
            <Bar map={mainMap} range={mainRange} wide={sharedRange !== null} />
          )}
          {sharedRange === null && <Bar map={galaxyMap} range={galaxyRange} />}
          {spectral && (
            <SpectrumFigure
              strip={strip}
              unit={cube?.unit ?? spectra?.unit ?? ''}
              lsf={lsf}
              stale={stale}
            />
          )}
          <section className={styles.shown}>
            <FigureTitle
              title="Galaxy shown"
              end={
                <ToolMenu
                  side="end"
                  label="The galaxy of the picture"
                  text={picked ?? 'Test galaxy'}
                  width={280}
                  entries={[
                    { label: 'Test galaxy', current: picked === null, onClick: () => pick(null) },
                    ...(galaxies.length > 0 ? [{ section: 'Of the project' }] : []),
                    ...galaxies.map((name) => ({
                      label: name,
                      current: picked === name,
                      onClick: () => pick(name),
                    })),
                  ]}
                />
              }
            />
            {picked === null ? (
              knobs &&
              // (an image has no velocities)
              KNOBS.filter(({ key }) => key !== 'rotation' || type !== 'pixel_brightness').map(
                ({ key, title, unit, valid, allowed }) => (
                  <Row
                    key={key}
                    label={title}
                    unit={unit}
                    control={
                      <>
                        <NumberInput
                          value={knobs[key]}
                          label={title}
                          valid={valid}
                          allowed={allowed}
                          onChange={(value) => setKnob(key, value)}
                        />
                        <Slider
                          label={title}
                          at={placeIn(spans[key], knobs[key])}
                          step={0.01}
                          onAt={(t) => setKnob(key, valueIn(spans[key], t))}
                        />
                      </>
                    }
                  />
                ),
              )
            ) : (
              <>
                <GalaxyFacts
                  params={withValues.includes(picked) ? `params/${picked}` : null}
                  placement={fresh?.placement ?? null}
                  moved={shift !== null}
                />
                <RowActions>
                  <Button kind="small" onClick={() => onOpenGalaxy(picked)}>
                    Open {picked}
                  </Button>
                </RowActions>
              </>
            )}
          </section>
        </div>
      </PictureBody>
    </Picture>
  );
}

// In place of the picture, while there is none
function Nothing({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <Picture label="The galaxy as observed">
      <Empty title={title}>{children}</Empty>
    </Picture>
  );
}

// The colour bar of a map (its room, while there is none), or of both
function Bar({
  map,
  range,
  wide,
}: {
  map: SkyMap | undefined;
  range: [number, number] | null;
  wide?: boolean;
}) {
  return (
    <div className={styles.bar} data-wide={wide || undefined}>
      {map && range && (
        <ColourBar range={range} diverging={map.colours !== 'sequential'} unit={map.unit} />
      )}
    </div>
  );
}

// A spectrum (its values against the velocities of its channels, km/s),
// what it is of, and the pixel, if it is of one; and an LSF (its values on
// channels of a width of its own, km/s)
interface Strip {
  values: (number | null)[];
  velocities: number[];
  of: string | null | undefined;
  pixel: [number, number] | null;
}
type Lsf = { values: number[]; step: number };

// An LSF to scale on a spectrum: about the mean velocity of its light, as
// tall as nearly half its peak
function lsfCurve({ values, velocities }: Strip, lsf: Lsf): [number, number][] {
  const light = values.map((v) => Math.max(0, v ?? 0));
  const total = light.reduce((sum, v) => sum + v, 0);
  const centre =
    total > 0
      ? light.reduce((sum, v, i) => sum + v * velocities[i], 0) / total
      : (velocities[0] + velocities[velocities.length - 1]) / 2;
  const scale = (0.45 * Math.max(...light)) / (Math.max(...lsf.values) || 1);
  const middle = (lsf.values.length - 1) / 2;
  return lsf.values.map((v, i) => [centre + (i - middle) * lsf.step, v * scale]);
}

function SpectrumFigure({
  strip,
  unit,
  lsf,
  stale,
}: {
  strip: Strip | undefined;
  unit: string;
  lsf: Lsf | null;
  stale: boolean;
}) {
  const curve = strip && lsf && lsf.values.length > 1 ? lsfCurve(strip, lsf) : null;
  return (
    <figure className={styles.spectrum} data-stale={stale || undefined}>
      <FigureTitle
        title="Spectrum"
        about={[strip?.of, unitText(unit)].filter(Boolean).join(', ')}
      />
      {strip ? (
        <SpectrumPlot
          values={strip.values}
          spectral={strip.velocities}
          unit="km/s"
          curve={curve ?? undefined}
        />
      ) : (
        <SpectrumPlace />
      )}
      <PlotKey
        entries={[
          { label: 'as observed', colour: 'fg' },
          ...(curve ? [{ label: 'LSF', colour: 'cat5' }] : []),
        ]}
      />
    </figure>
  );
}

// What the picture takes of a galaxy of the project: what gives the values
// of its parameters (null: their defaults), and where they place it
function GalaxyFacts({
  params,
  placement,
  moved,
}: {
  params: string | null;
  placement: Placement | null;
  moved: boolean;
}) {
  const { centre = null, systemic_velocity: velocity = null } = placement ?? {};
  return (
    <>
      <Fact label="Parameters">{params ?? 'by default'}</Fact>
      <Fact
        label="Centre"
        about="From the reference position of the observation; +x to the west, +y to the north"
      >
        {centre ? `${offsetText([centre[0], centre[1]], 4)}${moved ? ', moved' : ''}` : '—'}
      </Fact>
      <Fact label="Systemic velocity">
        {velocity === null ? '—' : `${readable(velocity, 4)} km/s`}
      </Fact>
    </>
  );
}

// The spectra of a galaxy along a slit, or of regions, as an observation
// sees them, with its noise (noisy) or not: a row of them for each channel
// (of velocities, km/s), their unit, and the floor of the signal of each
// (of noise; null: none)
interface Spectra {
  values: Float32Array;
  velocities: number[];
  unit: string;
  floors: Float32Array | null;
}

function useSpectra(observed: Evaluated | undefined, noisy: boolean): Spectra | undefined {
  const type = observed?.observation_type;
  const item =
    type === 'slit_spectra' || type === 'region_spectra' ? itemOf(observed, 'spectra') : undefined;
  const model = useValues(observed, item, 'model');
  const mock = useValues(observed, noisy ? item : undefined, 'mock');
  const isNoisy = noisy && item?.kinds.includes('mock') === true;
  const velocities = observed?.spectral_axis?.values;
  return useMemo(() => {
    if (!item || !velocities || !model) return undefined;
    const seen = { velocities, unit: item.unit ?? '' };
    if (!isNoisy) return { ...seen, values: model, floors: null };
    return (
      mock && {
        ...seen,
        values: mock,
        floors: noiseOfRegions(mock, model, item.shape.at(-1)!).map((noise) => MOMENTS_SNR * noise),
      }
    );
  }, [item, velocities, model, mock, isNoisy]);
}

// The values of an item of a galaxy observed (undefined: of none, or not read
// yet), with its noise (mock) or without
function useValues(
  observed: Evaluated | undefined,
  item: EvaluatedItem | undefined,
  kind: 'model' | 'mock',
): Float32Array | undefined {
  const { data, isPlaceholderData } = useView((item && observed) ?? null, {
    view: 'planes',
    item: item?.name ?? null,
    kinds: ['model', 'mock'],
    channel: 0,
  });
  return isPlaceholderData ? undefined : data?.of[kind]?.values;
}

// What a galaxy observed is called
const nameOf = ({ of }: Evaluated) => ('title' in of ? of.title : undefined);

const itemOf = (observed: Evaluated | undefined, name: string) =>
  observed?.items.find((item) => item.name === name);

// The spectrum of one of them
function spectrumOf({ values, velocities }: Spectra, place: number): (number | null)[] {
  const n = values.length / velocities.length;
  return velocities.map((_, c) =>
    Number.isFinite(values[c * n + place]) ? values[c * n + place] : null,
  );
}

// The range of the colours of light: from 0 to about its brightest
function lightRange(values: Float32Array | undefined): [number, number] | null {
  return values && values.some(Number.isFinite)
    ? [0, Math.max(robustRange(values, 'sequential')[1], 0)]
    : null;
}

// The range of the colours of two maps on one scale
function rangeOfBoth(
  a: [number, number] | null,
  b: [number, number] | null,
): [number, number] | null {
  return a && b && [Math.min(a[0], b[0]), Math.max(a[1], b[1])];
}

// The field of the picture: that of the observation, or a square about its
// slit, as wide as this is long (of no pixels)
function fieldOf(
  sampling: ObservationSampling | undefined,
): { centre: number[]; size: number[]; pixels: number[] | null } | undefined {
  const { field, slit } = sampling ?? {};
  if (field) return field;
  return slit ? { centre: slit.centre, size: [slit.length, slit.length], pixels: null } : undefined;
}

// The place picked of n, or by default the middle one
function middleOr(place: number | undefined, n: number): number | null {
  if (n === 0) return null;
  return place !== undefined && place < n ? place : Math.floor((n - 1) / 2);
}

// The maps of a galaxy as an observation sees it, of a quantity (see
// SkyMap): of the moments of its cube (about the line chosen, of several),
// or of its moment maps, or of its image; or of its regions, each of one
// value, of its spectra or its moments; and its cube, if it has one; with
// its noise (noisy), as it would measure them, the moments of a cube of the
// signal above it. Moment maps can be without that of the quantity (it is
// then lacking), if its order is not among those observed.
function useObservedMaps(
  observed: Evaluated | undefined,
  noisy: boolean,
  quantity: Quantity,
  line: string | null,
  inRegions: InRegions | null,
  spectra: Spectra | undefined,
): {
  map: SkyMap | undefined;
  cube: EvaluatedItem | undefined;
  // Which of the arrays they are of
  kind: 'model' | 'mock';
  pending: boolean;
  lacking: boolean;
} {
  const hasNoise = noisy && observed?.items.some(({ kinds }) => kinds.includes('mock')) === true;
  const kind = hasNoise ? 'mock' : 'model';
  const type = observed?.observation_type;
  const cube = type === 'pixel_spectra' ? itemOf(observed, 'spectra') : undefined;
  const moments = useView((cube && observed) ?? null, {
    view: 'moments',
    item: 'spectra',
    kinds: [kind],
    maps: Object.values(MOMENT_OF),
    seed_snr: hasNoise ? MOMENTS_SNR : 0,
    line: lineShown(observed?.lines ?? [], line),
    channels: null,
  });
  const ofMoments = type === 'pixel_moments' || type === 'region_moments';
  const item = ofMoments
    ? itemOf(observed, MOMENT_OF[quantity])
    : type === 'pixel_brightness' && quantity === 'intensity'
      ? itemOf(observed, 'brightness')
      : undefined;
  const light = ofMoments ? itemOf(observed, 'moment0') : undefined;
  const itemValues = useValues(observed, item, kind);
  const lightValues = useValues(observed, light, kind);
  const ofCube = moments.isPlaceholderData ? undefined : moments.data?.of[kind];
  const pending = moments.isFetching;
  const lacking = ofMoments && item === undefined;
  const seen = type === 'region_spectra' ? itemOf(observed, 'spectra') : undefined;
  const map = useMemo(() => {
    const source = cube ?? item ?? seen;
    const frame = skyFrameOf(observed?.sky ?? null);
    if (!source || !frame) return undefined;
    let values: Float32Array | undefined;
    let intensity: Float32Array | undefined;
    if (cube) {
      values = ofCube?.get(MOMENT_OF[quantity]);
      intensity = ofCube?.get('moment0');
    } else if (seen) {
      const moments =
        spectra && momentsOfRegions(spectra.values, spectra.velocities, spectra.floors);
      values = moments?.[quantity];
      intensity = moments?.intensity;
    } else {
      values = itemValues;
      intensity = lightValues;
    }
    if (!values) return undefined;
    const unit =
      quantity === 'intensity'
        ? cube || seen
          ? unitOfMoment('moment0', (cube ?? seen)!.unit)
          : unitText(item?.unit)
        : 'km/s';
    const isOfRegions = seen !== undefined || type === 'region_moments';
    const own =
      quantity === 'intensity' || (!item && hasNoise)
        ? values
        : faintOut(values, intensity, isOfRegions ? ROUNDING : FAINT);
    const about = {
      colours:
        quantity === 'velocity'
          ? (observed?.placement?.systemic_velocity ?? ('median' as const))
          : ('sequential' as const),
      zero: quantity === 'intensity',
      unit,
    };
    if (!isOfRegions) {
      const [nx, ny] = pixelsOf(source);
      return { values: own, nx, ny, frame, ...about } satisfies SkyMap;
    }
    // (those of regions, on the pixels of their map)
    if (!inRegions) return undefined;
    const [nx, ny] = inRegions.pixels;
    return {
      values: onPixels(own, inRegions.region),
      nx,
      ny,
      frame: finerFrame(frame, inRegions.finer),
      ...about,
    } satisfies SkyMap;
  }, [
    cube,
    item,
    seen,
    type,
    ofCube,
    itemValues,
    lightValues,
    quantity,
    observed,
    hasNoise,
    inRegions,
    spectra,
  ]);
  return { map, cube, kind, pending, lacking };
}

// The values of a map where the light is above a fraction of the brightest
// (see FAINT); NaN elsewhere
function faintOut(
  values: Float32Array,
  light: Float32Array | undefined,
  faint: number,
): Float32Array {
  if (!light) return values;
  let peak = 0;
  for (const v of light) if (Number.isFinite(v) && v > peak) peak = v;
  return values.map((v, i) => (Number.isFinite(light[i]) && light[i] > faint * peak ? v : NaN));
}

// The map of a quantity of a render of a galaxy (see SkyMap), over the
// field about a centre that it was rendered on
function galaxyMapOf(
  render: ReturnType<typeof useGalaxyRender>['data'],
  quantity: Quantity,
  centre: [number, number],
): SkyMap | undefined {
  const values =
    render?.maps[{ intensity: 'light', velocity: 'velocity', dispersion: 'dispersion' }[quantity]];
  if (!render || !values) return undefined;
  const n = render.size;
  return {
    values: quantity === 'intensity' ? values : faintOut(values, render.maps.light, FAINT),
    nx: n,
    ny: n,
    frame: frameAbout(centre, render.step, [n, n]),
    colours: quantity === 'velocity' ? (render.vsys ?? 'median') : 'sequential',
    zero: quantity === 'intensity',
    unit: quantity === 'intensity' ? '' : 'km/s',
  };
}

// Why the galaxy is not all in the observation, if it is not
function outsideText({
  is_in_field: inField,
  is_in_channels: inChannels,
  systemic_velocity: velocity,
}: Placement): string | null {
  if (inField === false) return 'its centre is outside the field';
  if (inChannels === false && velocity !== null)
    return `its velocity, ${readable(velocity, 4)} km/s, is outside the channels`;
  return null;
}

// Whether a state has held for a time (ms): e.g. a render under way for
// long enough to say so
function useLater(on: boolean, ms: number): boolean {
  const [late, setLate] = useState(false);
  useEffect(() => {
    if (!on) {
      setLate(false);
      return;
    }
    const timer = setTimeout(() => setLate(true), ms);
    return () => clearTimeout(timer);
  }, [on, ms]);
  return on && late;
}
