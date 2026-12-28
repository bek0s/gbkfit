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
// pixel of a cube shows its spectrum, with the LSF to scale. What the
// library notes as it makes the picture is given to the screen, which
// counts it with the problems. The picture keeps its last state while the
// next is made, or while the observation or the galaxy cannot be drawn:
// then dimmed, why beside its name (so that nothing moves or flashes, and
// nothing old passes for new). Of a kind it does not draw, it is a note
// alone.
import { useDebouncedValue } from '@mantine/hooks';
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { blockPath, useGalaxyRender, useMaps, useMoments, useObserved, useOptionalPiece, usePiece, useProject, useSpectrum, type ObservationSampling, type Observed } from '../../api/queries';
import { ColourBar } from '../../components/ColourBar';
import { mapUnit, SNR } from '../../components/CubeViewer';
import { readable, significant } from '../../components/format';
import { LinePick, lineShown } from '../../components/LinePick';
import { offsetText, PictureName } from '../../components/MapPanel';
import { placeIn, valueIn } from '../../components/ParamRow';
import { problemText, useProblemList } from '../../components/Problems';
import { isObject, type Options } from '../../components/schema';
import { frameAbout, type SkyFrame } from '../../components/sky';
import { zoomed } from '../../components/SkyMarks';
import { SpectrumPlot } from '../../components/SpectrumPlot';
import { Button } from '../../components/ui/basics';
import { Check } from '../../components/ui/inputs';
import { Fact, NumberInput, Row, Track } from '../../components/ui/rows';
import { FieldTool, Picture, PlotKey, ToolBar, ToolMenu, ViewTabs } from '../../components/ui/views';
import { unitText } from '../../components/units';
import { useLast } from '../../components/useLast';
import type { Ellipse } from './model';
import { mapRange, SkyPlane, type SkyMap } from './Planes';
import { knobSpans, seesLines, startKnobs, testGalaxy, type TestKnobs } from './testGalaxy';

type Quantity = 'intensity' | 'velocity' | 'dispersion';

const QUANTITIES: { value: Quantity; label: string }[] = [
  { value: 'intensity', label: 'Intensity' },
  { value: 'velocity', label: 'Velocity' },
  { value: 'dispersion', label: 'Dispersion' },
];

// The knobs of the test galaxy, each a number and a slider: what it is,
// its unit, and the values it can take
const KNOBS: { key: keyof TestKnobs; title: string; unit: string; valid: (value: number) => boolean; allowed: string }[] = [
  { key: 'inclination', title: 'Inclination', unit: '°', valid: (v) => v >= 0 && v <= 90, allowed: '0 to 90' },
  { key: 'angle', title: 'Position angle', unit: '°', valid: Number.isFinite, allowed: 'a number' },
  { key: 'size', title: 'Size', unit: '″', valid: (v) => Number.isFinite(v) && v > 0, allowed: 'above 0' },
  { key: 'rotation', title: 'Rotation', unit: 'km/s', valid: (v) => Number.isFinite(v) && v >= 0, allowed: '0 or more' },
];

// The kinds of observations the picture draws (on a grid of pixels), and
// the names of the maps of each quantity: of the moments of a cube (see
// the server's /views/moments), of the items of moment maps, of an image
const DRAWN = ['pixel_spectra', 'pixel_moments', 'pixel_brightness'];
const MOMENT_MAPS: Record<Quantity, string> = { intensity: 'flux', velocity: 'velocity', dispersion: 'dispersion' };
const ITEM_MAPS: Record<Quantity, string> = { intensity: 'moment0', velocity: 'moment1', dispersion: 'moment2' };

// The pixels across the view of the galaxy before the observation
const GALAXY_PIXELS = 200;

// The light below this fraction of the brightest pixel has no velocity
// nor dispersion shown (the light of a model has no edge: e.g. that of an
// exponential disk reaches beyond its last ring)
const FAINT = 0.01;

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
  const field = useLast(sampling?.field ?? undefined) ?? null;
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
    if (knobs === null && fieldWidth !== null) setKnobs(startKnobs(fieldWidth));
  }, [knobs, fieldWidth]);
  const width = zoom ?? fieldWidth ?? 100;
  // (a quantity an image has not: its light)
  const shownQuantity: Quantity = type === 'pixel_brightness' ? 'intensity' : quantity;

  // The galaxy: the test galaxy, at the centre of the field, its systemic
  // velocity at the centre of the channels; or a galaxy of the project,
  // and its parameters as its params block gives them
  const lines = seesLines(options);
  const info = useProject(project);
  const paramsNames = info.data?.pieces.params;
  const piece = usePiece(picked ? blockPath(project, info.data, 'galaxies', picked) : null);
  const params = useOptionalPiece(blockPath(project, info.data, 'params', picked ?? ''), picked !== null && paramsNames ? paramsNames.includes(picked) : undefined);
  const galaxy = useMemo(() => {
    if (picked === null) {
      if (!field || !knobs) return null;
      const vsys = channels ? (channels.first + channels.last) / 2 : 0;
      return { ...testGalaxy(knobs, [field.centre[0] + dx, field.centre[1] + dy], vsys, lines), label: 'test' };
    }
    if (!isObject(piece.data) || params.isPending) return null;
    const properties = isObject(params.data) && isObject(params.data.properties) ? params.data.properties : {};
    return { options: piece.data, properties, label: picked };
  }, [picked, field, knobs, channels, lines, piece.data, params.data, params.isPending, dx, dy]);

  // What the views are of, as they settle: the galaxy, the observation,
  // and how far a galaxy of the project is dragged (the server moves it)
  const [askedKey] = useDebouncedValue(JSON.stringify({ galaxy, options, canDraw, moved: picked === null ? null : shift }), SETTLE_MS);
  const asked = useMemo(() => JSON.parse(askedKey) as { galaxy: typeof galaxy; options: Options; canDraw: boolean | null; moved: [number, number] | null }, [askedKey]);
  const observed = useObserved(project, asked.galaxy && asked.canDraw === true && DRAWN.includes(String(asked.options.type)) ? asked.galaxy.options : undefined, asked.galaxy?.properties ?? {}, asked.options, null, asked.galaxy?.label, null, asked.moved, noisy);
  // (whether it could be drawn, as last known; and the fields of the
  // errors that keep it from being drawn)
  const couldDraw = useLast(canDraw ?? undefined) ?? true;
  const needed = [...new Map(useProblemList().filter((p) => p.problem.severity === 'error' && p.label).map((p) => [p.label, p])).values()];
  // (the last galaxy observed as it is, which it is, and how far it was
  // moved)
  const current = observed.data && !observed.isPlaceholderData ? { ...observed.data, label: asked.galaxy?.label, moved: asked.moved } : undefined;
  const lastObserved = useLast(current);
  const maps = useObservedMaps(observed.data, noisy, shownQuantity, line);
  const lastMap = useLast(maps.map);
  const mainMap = maps.lacking ? undefined : lastMap;
  const cube = maps.cube;

  // The galaxy before the observation, over the same field as the main
  // view: the test galaxy, moved itself; a galaxy of the project as its
  // parameters place it, the field moved the other way
  const back = picked === null ? [0, 0] : (asked.moved ?? [0, 0]);
  const renderField = field ? { width, centre: [field.centre[0] - back[0], field.centre[1] - back[1]] as [number, number] } : null;
  // (where the galaxy is without the drag, and with it, which a drag in
  // its view sets: the test galaxy at the centre of the field; a galaxy
  // of the project where its parameters place it, once known)
  const placed = lastObserved?.label === picked && lastObserved?.placement?.centre ? lastObserved.placement.centre : null;
  const home: [number, number] | null = picked === null ? (field ? [field.centre[0], field.centre[1]] : null) : placed ? [placed[0] - (lastObserved?.moved?.[0] ?? 0), placed[1] - (lastObserved?.moved?.[1] ?? 0)] : null;
  const galaxyCentre: [number, number] | null = home ? [home[0] + dx, home[1] + dy] : null;
  const drag = (at: [number, number]) => home && setShift([at[0] - home[0], at[1] - home[1]]);
  const render = useGalaxyRender(project, drawn && asked.galaxy && renderField ? asked.galaxy.options : undefined, asked.galaxy?.properties ?? {}, 'sky', GALAXY_PIXELS, renderField);
  const [originX, originY] = field?.centre ?? [0, 0];
  const galaxyMap = useLast(useMemo(() => galaxyMapOf(render.data, shownQuantity, [originX, originY]), [render.data, shownQuantity, originX, originY]));
  // (the velocities and dispersions of both views in the colours of the
  // main one, to compare them, of a galaxy in the field)
  const inField = lastObserved?.placement?.in_field === true;
  const sharedRange = useMemo(() => (drawn && inField ? mapRange(mainMap) : null), [drawn, inField, mainMap]);

  // The spectrum of the pixel picked (by default, the middle one)
  const nx = cube?.shape[0] ?? 0;
  const ny = cube?.shape[1] ?? 0;
  const at: [number, number] | null = cube ? (pixel && pixel[0] < nx && pixel[1] < ny ? pixel : [Math.floor((nx - 1) / 2), Math.floor((ny - 1) / 2)]) : null;
  const spectrum = useSpectrum(cube?.path ?? '', 0, at, null, null, cube !== undefined && at !== null);
  const strip = useLast(spectrum.data && spectrum.data.spectral ? { values: spectrum.data.values, velocities: spectrum.data.spectral, pixel: at } : undefined);
  // Why the main view is not the galaxy through the observation as it is:
  // a problem of the observation, or of the galaxy (the last picture,
  // dimmed: stale), or a render that takes long (not one of a moment,
  // which would flash)
  const slow = useLater(observed.isFetching || maps.pending, SLOW_MS);
  const of = asked.galaxy?.label === 'test' ? 'the test galaxy' : (asked.galaxy?.label ?? 'the galaxy');
  const failed = observed.isError ? `${of}: ${problemText(observed.error.message)}` : null;
  const stale = !couldDraw || failed !== null;
  const note: { text: string; bad: boolean } | null = !couldDraw
    ? { text: unsampled ?? 'the last picture', bad: unsampled === null }
    : failed
      ? { text: failed, bad: true }
      : slow
        ? { text: mainMap ? 'drawing the next…' : 'drawing…', bad: false }
        : maps.lacking
          ? { text: `no ${shownQuantity} among its moments`, bad: false }
          : null;
  const galaxyStale = render.isError || failed !== null;
  // (what the picture says of the observation and the galaxy, if it is of
  // them as they are)
  const fresh = !stale && lastObserved?.label === asked.galaxy?.label ? lastObserved : undefined;
  const outside = fresh?.placement ? outsideText(fresh.placement) : null;
  const notesKey = JSON.stringify(fresh?.notes ?? []);
  useEffect(() => onNotes(JSON.parse(notesKey) as string[]), [notesKey, onNotes]);
  useEffect(() => () => onNotes([]), [onNotes]);

  // (a galaxy picked, where it is, undragged)
  const pick = (name: string | null) => {
    setPicked(name);
    setShift(null);
  };
  const spans = knobSpans(fieldWidth);
  const setKnob = (key: keyof TestKnobs, value: number) => setKnobs((k) => (k ? { ...k, [key]: value } : k));

  if (!drawn) return <Nothing title={`No picture of ${kindTitle.toLowerCase()} yet`} />;
  // (nothing drawn yet, and nothing to draw: what the observation needs,
  // each leading to its field)
  if (!mainMap && (!couldDraw || !field)) {
    const isReading = couldDraw && sampling === undefined;
    return (
      <Nothing title={isReading ? 'Reading the observation…' : 'Nothing to draw yet'}>
        {needed.length > 0 ? (
          <div className="ob-needs">
            {needed.map(({ label, lead }) => (
              <button key={label} type="button" onClick={lead}>
                {label}
              </button>
            ))}
          </div>
        ) : (
          unsampled && <p className="note">{unsampled}</p>
        )}
      </Nothing>
    );
  }
  const spectral = type === 'pixel_spectra';
  const mainRange = mapRange(mainMap);
  const galaxyRange = sharedRange ?? mapRange(galaxyMap);
  const pixelsText = field ? `${field.pixels[0]} × ${field.pixels[1]} pixels${pair ? ` of ${pair.dataset}` : ''}` : '';
  return (
    <Picture label="The galaxy as observed" className="ob-picture">
      <ViewTabs label="What the maps show" items={type === 'pixel_brightness' ? QUANTITIES.slice(0, 1) : QUANTITIES} value={shownQuantity} onChange={setQuantity} />
      <ToolBar
        end={
          <FieldTool
            text={`${significant(width, 3)}″`}
            whole="The field of the observation"
            onWider={() => setZoom(zoomed(width, true))}
            onNarrower={() => setZoom(zoomed(width, false))}
            onWhole={zoom === null ? undefined : () => setZoom(null)}
          />
        }
      >
        {hasPsf && <Check checked={showPsf} label="PSF" title="The PSF to scale" disabled={psf === null} onChange={setShowPsf} />}
        <Check checked={showPixels} label="Pixels" title="The pixels as they are, and their lines" onChange={setShowPixels} />
        {hasNoise && <Check checked={showNoise} label="Noise" title="The noise of the observation, drawn once: the maps are then of the signal above it" onChange={setShowNoise} />}
        <LinePick lines={observed.data?.lines ?? []} chosen={line} onChoose={setLine} />
      </ToolBar>
      <div className="picture-body ob-body">
        <div className="ob-pictures">
          <figure data-stale={stale || undefined}>
            <PictureName
              title="As observed"
              about={
                note ? (
                  <span className="picture-about" data-bad={note.bad || undefined} title={note.text}>
                    {note.text}
                  </span>
                ) : (
                  <span title={pair ? `The dataset that the fit ${pair.setup} pairs it with` : undefined}>{pixelsText}</span>
                )
              }
            />
            <SkyPlane map={mainMap} range={mainRange} width={width} psf={showPsf ? psf : null} grid={showPixels} pixels compass picked={spectral ? (strip?.pixel ?? at) : null} onPick={spectral ? setPixel : undefined} />
          </figure>
          <figure data-stale={galaxyStale || undefined}>
            <PictureName
              title={picked ?? 'The galaxy'}
              about={
                <span className="picture-about" data-warn={outside !== null || undefined}>
                  {outside ?? 'before the observation'}
                </span>
              }
            />
            <SkyPlane map={galaxyMap} range={galaxyRange} width={width} origin={field ? [field.centre[0], field.centre[1]] : undefined} centre={galaxyCentre} onCentre={home ? drag : undefined} />
          </figure>
          <Bar map={mainMap} range={mainRange} wide={sharedRange !== null} />
          {sharedRange === null && <Bar map={galaxyMap} range={galaxyRange} />}
          {spectral && <SpectrumFigure strip={strip} unit={cube?.unit ?? ''} lsf={lsf} stale={stale} />}
          <section className="ob-shown">
            <PictureName title="Galaxy shown">
              <span className="picture-name-end">
                <ToolMenu
                  label="The galaxy of the picture"
                  text={picked ?? 'Test galaxy'}
                  width={280}
                  entries={[
                    { label: 'Test galaxy', current: picked === null, onClick: () => pick(null) },
                    ...(galaxies.length > 0 ? [{ section: 'Of the project' }] : []),
                    ...galaxies.map((name) => ({ label: name, current: picked === name, onClick: () => pick(name) })),
                  ]}
                />
              </span>
            </PictureName>
            {picked === null ? (
              knobs &&
              // (an image has no velocities)
              KNOBS.filter(({ key }) => key !== 'rotation' || type !== 'pixel_brightness').map(({ key, title, unit, valid, allowed }) => (
                <Row
                  key={key}
                  title={title}
                  unit={unit}
                  box={<NumberInput value={knobs[key]} label={title} valid={valid} allowed={allowed} onChange={(value) => setKnob(key, value)} />}
                  beside={<Track label={title} at={placeIn(spans[key], knobs[key])} step={0.01} onAt={(t) => setKnob(key, valueIn(spans[key], t))} />}
                />
              ))
            ) : (
              <>
                <GalaxyFacts params={paramsNames?.includes(picked) ? `params/${picked}` : null} placement={fresh?.placement ?? null} moved={shift !== null} />
                <div className="ob-part-acts">
                  <Button kind="small" onClick={() => onOpenGalaxy(picked)}>
                    Open {picked}
                  </Button>
                </div>
              </>
            )}
          </section>
        </div>
      </div>
    </Picture>
  );
}

// In place of the picture, while there is none
function Nothing({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <Picture label="The galaxy as observed">
      <div className="ob-empty">
        <b>{title}</b>
        {children}
      </div>
    </Picture>
  );
}

// The colour bar of a map (its room, while there is none), or of both
function Bar({ map, range, wide }: { map: SkyMap | undefined; range: [number, number] | null; wide?: boolean }) {
  return (
    <div className="ob-bar" data-wide={wide || undefined}>
      {map && range && <ColourBar range={range} diverging={map.colours !== 'sequential'} unit={map.unit} />}
    </div>
  );
}

// The spectrum of a pixel (its values against the velocities of its
// channels, km/s), and an LSF (its values on channels of a width of its
// own, km/s)
interface Strip {
  values: (number | null)[];
  velocities: number[];
  pixel: [number, number] | null;
}
type Lsf = { values: number[]; step: number };

// An LSF to scale on a spectrum: about the mean velocity of its light, as
// tall as nearly half its peak
function lsfCurve({ values, velocities }: Strip, lsf: Lsf): [number, number][] {
  const light = values.map((v) => Math.max(0, v ?? 0));
  const total = light.reduce((sum, v) => sum + v, 0);
  const centre = total > 0 ? light.reduce((sum, v, i) => sum + v * velocities[i], 0) / total : (velocities[0] + velocities[velocities.length - 1]) / 2;
  const scale = (0.45 * Math.max(...light)) / (Math.max(...lsf.values) || 1);
  const middle = (lsf.values.length - 1) / 2;
  return lsf.values.map((v, i) => [centre + (i - middle) * lsf.step, v * scale]);
}

function SpectrumFigure({ strip, unit, lsf, stale }: { strip: Strip | undefined; unit: string; lsf: Lsf | null; stale: boolean }) {
  const curve = strip && lsf && lsf.values.length > 1 ? lsfCurve(strip, lsf) : null;
  return (
    <figure className="ob-spectrum" data-stale={stale || undefined}>
      <PictureName title="Spectrum" about={[strip?.pixel && `of pixel ${strip.pixel[0]}, ${strip.pixel[1]}`, unitText(unit)].filter(Boolean).join(', ')} />
      {strip ? <SpectrumPlot values={strip.values} spectral={strip.velocities} unit="km/s" channel={null} curve={curve} /> : <div className="spectrum" />}
      <PlotKey items={[{ label: 'as observed', colour: 'var(--fg)' }, ...(curve ? [{ label: 'LSF', colour: 'var(--cat5)' }] : [])]} />
    </figure>
  );
}

// What the picture takes of a galaxy of the project: what gives the values
// of its parameters (null: their defaults), and where they place it
function GalaxyFacts({ params, placement, moved }: { params: string | null; placement: Observed['placement'] | null; moved: boolean }) {
  const { centre = null, velocity = null } = placement ?? {};
  return (
    <>
      <Fact title="Parameters">{params ?? 'by default'}</Fact>
      <Fact title="Centre" about="From the reference position of the observation; +x to the west, +y to the north">
        {centre ? `${offsetText([centre[0], centre[1]], 4)}${moved ? ', moved' : ''}` : '—'}
      </Fact>
      <Fact title="Systemic velocity">{velocity === null ? '—' : `${readable(velocity, 4)} km/s`}</Fact>
    </>
  );
}

// The maps of a galaxy as an observation sees it, of a quantity (see
// SkyMap): of the moments of its cube (about the line chosen, of several),
// or of its moment maps, or of its image; and its cube, if it has one; with
// its noise (noisy), as it would measure them, the moments of a cube of the
// signal above it. Moment maps can be without that of the quantity (it is
// then lacking), if its order is not among those observed.
function useObservedMaps(observed: Observed | undefined, noisy: boolean, quantity: Quantity, line: string | null): { map: SkyMap | undefined; cube: Observed['arrays'][number] | undefined; pending: boolean; lacking: boolean } {
  const hasNoise = noisy && observed?.arrays.some((a) => a.kind === 'mock') === true;
  const models = observed?.arrays.filter((a) => a.kind === (hasNoise ? 'mock' : 'model')) ?? [];
  const type = observed?.type;
  const cube = type === 'pixel_spectra' ? models.find((a) => a.item === 'spectra') : undefined;
  const moments = useMoments(cube?.path ?? '', 0, hasNoise ? SNR : 0, cube !== undefined, 'moments', null, lineShown(observed?.lines ?? [], line));
  const item = type === 'pixel_moments' ? models.find((a) => a.item === ITEM_MAPS[quantity]) : type === 'pixel_brightness' && quantity === 'intensity' ? models.find((a) => a.item === 'brightness') : undefined;
  const light = type === 'pixel_moments' ? models.find((a) => a.item === 'moment0') : undefined;
  const [itemValues, lightValues] = useMaps([...(item ? [{ path: item.path, hdu: 0 }] : []), ...(light && light !== item ? [{ path: light.path, hdu: 0 }] : [])]);
  const pending = moments.isFetching;
  const lacking = type === 'pixel_moments' && item === undefined;
  const map = useMemo(() => {
    const source = cube ?? item;
    if (!source) return undefined;
    const [nx, ny] = source.shape;
    let values: Float32Array | undefined;
    let intensity: Float32Array | undefined;
    if (cube) {
      const named = (name: string) => moments.data?.find((a) => a.info.name === name)?.values;
      values = named(MOMENT_MAPS[quantity]);
      intensity = named('flux');
    } else {
      values = itemValues;
      intensity = light === item ? itemValues : lightValues;
    }
    if (!values) return undefined;
    const unit = quantity === 'intensity' ? (cube ? mapUnit('flux', cube.unit) : unitText(item?.unit)) : 'km/s';
    const frame: SkyFrame = { step: [source.step[0], source.step[1]], rpix: [source.rpix[0], source.rpix[1]], rota: observed?.rota ?? 0 };
    const shown = quantity === 'intensity' || (cube && hasNoise) ? values : faintOut(values, intensity);
    return { values: shown, nx, ny, frame, colours: quantity === 'velocity' ? (observed?.placement?.velocity ?? 'median') : 'sequential', zero: quantity === 'intensity', unit } satisfies SkyMap;
  }, [cube, item, light, moments.data, itemValues, lightValues, quantity, observed, hasNoise]);
  return { map, cube, pending, lacking };
}

// The values of a map where the light is not faint (see FAINT); NaN
// elsewhere
function faintOut(values: Float32Array, light: Float32Array | undefined): Float32Array {
  if (!light) return values;
  let peak = 0;
  for (const v of light) if (Number.isFinite(v) && v > peak) peak = v;
  return values.map((v, i) => (Number.isFinite(light[i]) && light[i] > FAINT * peak ? v : NaN));
}

// The map of a quantity of a render of a galaxy (see SkyMap), over the
// field about a centre that it was rendered on
function galaxyMapOf(render: ReturnType<typeof useGalaxyRender>['data'], quantity: Quantity, centre: [number, number]): SkyMap | undefined {
  const values = render?.maps[{ intensity: 'light', velocity: 'velocity', dispersion: 'dispersion' }[quantity]];
  if (!render || !values) return undefined;
  const n = render.size;
  return {
    values: quantity === 'intensity' ? values : faintOut(values, render.maps.light),
    nx: n,
    ny: n,
    frame: frameAbout(centre, render.step, [n, n]),
    colours: quantity === 'velocity' ? (render.vsys ?? 'median') : 'sequential',
    zero: quantity === 'intensity',
    unit: quantity === 'intensity' ? '' : 'km/s',
  };
}

// Why the galaxy is not all in the observation, if it is not
function outsideText({ in_field: inField, in_channels: inChannels, velocity }: NonNullable<Observed['placement']>): string | null {
  if (inField === false) return 'its centre is outside the field';
  if (inChannels === false && velocity !== null) return `its velocity, ${readable(velocity, 4)} km/s, is outside the channels`;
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
