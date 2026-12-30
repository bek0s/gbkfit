// The picture of an observation. One map shows a galaxy as the observation sees it, i.e. on its
// pixels and through its instrument. The other map shows the same galaxy before the observation.
// Both maps show the same field, which is that of the observation or a zoom of it. They share one
// scale of colours if their values can be compared. This is not so for the light, which has
// different units, nor for a galaxy outside the field.
//
// The galaxy is only used for the picture, and is not saved. It is a test galaxy with a few knobs,
// or a galaxy of the project. A drag in the second map moves the galaxy in both maps. A click on a
// pixel of a cube, on a position of a slit, or on a region shows the spectrum there, with the LSF
// to scale.
//
// The last picture stays until the next one arrives, and while the observation or the galaxy cannot
// be drawn. In the second case, and if the next picture is late, the last picture is dimmed and a
// note says why. Thus nothing moves or flashes, and an old picture is not taken for a new one.
import { useMemo, useState } from 'react';
import { drawnKindOf } from '@/entities/observation/kinds';
import { regionName } from '@/entities/observation/regions';
import { slitSpectra } from '@/entities/observation/slit';
import { LinePick } from '@/features/viewers/LinePick';
import { significant } from '@/shared/lib/format';
import { nextField, type Ellipse } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import { useLast } from '@/shared/lib/useLast';
import { useLasting } from '@/shared/lib/useLasting';
import { ColourBar } from '@/shared/map/ColourBar';
import type { Pixel } from '@/shared/map/pixels';
import { useStretch } from '@/shared/map/stretch';
import { Checkbox } from '@/shared/ui/field/Checkbox';
import { FigureTitle, type PictureNote } from '@/shared/ui/view/FigureTitle';
import { Picture, PictureBody } from '@/shared/ui/view/Picture';
import { FieldTool, ToolBar } from '@/shared/ui/view/ToolBar';
import { ViewTabs } from '@/shared/ui/view/ViewTabs';
import { AboutGalaxy, AboutSeen, type FitPair } from './About';
import { GalaxyPicker } from './GalaxyPicker';
import { NoPicture, NothingToDraw } from './NoPicture';
import styles from './ObservationPicture.module.css';
import { ObservedSpectrum, type LsfShown } from './ObservedSpectrum';
import { outlineOfRegion, outlinesOf } from './outlines';
import { QUANTITIES, type SeenQuantity } from './quantities';
import { lightRange, mapRange, rangeOfBoth, type ColourRange, type SkyMap } from './skyMap';
import { SkyPlane } from './SkyPlane';
import { SlitPlane } from './SlitPlane';
import { useGalaxyMap } from './useGalaxyMap';
import { fieldWidthOf, type Offset } from './useGalaxyShown';
import type { DrawnObservation } from './useObservationPicture';
import { evaluatedName, type ObservedGalaxy } from './useObservedGalaxy';
import { useObservedMap } from './useObservedMap';
import { useObservedSpectra } from './useObservedSpectra';
import type { Sampled } from './useSampled';
import { useSpectrumShown } from './useSpectrumShown';

// The time after which a note says that a map is awaited (ms)
const SLOW_MS = 1000;

export function ObservationPicture({
  project,
  drawn,
  kindTitle,
  pair,
  unsampled,
  hasPsf,
  psf,
  lsf,
  galaxies,
  onOpenGalaxy,
}: {
  project: string;
  drawn: DrawnObservation;
  // The title of the kind of the observation
  kindTitle: string;
  // If the observation takes its sampling from data: the dataset that gives it, with the fit that
  // pairs them, or the reason why there is no dataset
  pair: FitPair | null;
  unsampled: string | null;
  hasPsf: boolean;
  // The PSF and the LSF; null if they are not drawn, e.g. because they are hidden
  psf: Ellipse | null;
  lsf: LsfShown | null;
  // The names of the galaxies of the project
  galaxies: string[];
  onOpenGalaxy: (name: string) => void;
}) {
  const { options, sampled, shown, observed, couldDraw, isWrong, isNoisy, placement } = drawn;
  const drawnKind = drawnKindOf(options?.type);
  const isSlit = drawnKind?.at === 'slit';
  // An image has only light, and no velocities
  const isImage = drawnKind?.measures === 'brightness';
  const { field, slit, inRegions } = sampled;
  const fieldWidth = fieldWidthOf(field);

  const [chosen, setChosen] = useState<SeenQuantity>('velocity');
  const quantity: SeenQuantity = isImage ? 'intensity' : chosen;
  const [line, setLine] = useState<string | null>(null);
  const [showPsf, setShowPsf] = useState(true);
  const [showPixels, setShowPixels] = useState(true);
  const [zoom, setZoom] = useState<number | null>(null);
  const width = zoom ?? fieldWidth ?? 100;
  const [pixel, setPixel] = useState<Pixel | null>(null);

  // The galaxy as the observation sees it
  const { picked, shift } = shown;
  const { last, failed } = observed;
  const spectra = useObservedSpectra(observed.data, isNoisy);
  const observedMap = useObservedMap({
    observed: observed.data,
    isNoisy,
    quantity,
    line,
    inRegions,
    spectra,
  });
  const { cube, kind, isLacking } = observedMap;
  const lastMap = useLast(observedMap.map);
  const map = isLacking ? undefined : lastMap;
  const alongSlit = useLast(
    useMemo(
      () => (isSlit && slit ? slitSpectra(spectra, slit) : undefined),
      [isSlit, slit, spectra],
    ),
  );
  const seen = isSlit ? alongSlit : map;

  // The galaxy before the observation
  const galaxy = useGalaxyMap({
    project,
    galaxy: drawnKind ? shown.galaxy : null,
    field,
    width,
    moved: (picked !== null && shift) || [0, 0],
    quantity,
  });
  const home = homeOf(picked, field, last);
  const centre: Offset | null = home && [home[0] + (shift?.[0] ?? 0), home[1] + (shift?.[1] ?? 0)];

  const ownRange = useMemo(() => mapRange(map), [map]);
  const galaxyRange = useMemo(() => mapRange(galaxy.map), [galaxy.map]);
  // Both maps have the range of colours of the observed map, so that they can be compared. An
  // observed map of regions can have very few values. The range then covers both maps.
  const isCompared = quantity !== 'intensity' && last?.placement?.is_in_field === true;
  const sharedRange = isCompared
    ? inRegions
      ? rangeOfBoth(ownRange, galaxyRange)
      : ownRange
    : null;
  const slitRange = useMemo(() => lightRange(alongSlit?.values), [alongSlit]);
  const slitColours = useStretch('slit');

  const frame = lastMap?.frame;
  const outlines = useMemo(() => outlinesOf(isSlit, sampled, frame), [isSlit, sampled, frame]);
  const { spectrum, at, place } = useSpectrumShown({
    observed: observed.data,
    pixel,
    cube,
    kind,
    spectra,
    alongSlit: isSlit ? alongSlit : null,
    inRegions,
  });

  const isStale = isWrong || observed.isLate;
  const isSlow = useLasting(observedMap.isPending, SLOW_MS) || observed.isLate;
  const note = ((): PictureNote | null => {
    if (couldDraw === false)
      return { text: unsampled ?? 'The observation has an error', isBad: unsampled === null };
    if (failed !== null) return { text: failed, isBad: true };
    if (isSlow) return { text: seen ? 'drawing the next…' : 'drawing…', isBad: false };
    if (isLacking) return { text: `no ${quantity} among its moments`, isBad: false };
    return null;
  })();

  if (!drawnKind) return <NoPicture title={`No picture of ${kindTitle.toLowerCase()} yet`} />;
  if (!seen && (couldDraw === false || !field))
    return couldDraw !== false && drawn.isReading ? (
      <NoPicture title="Reading the observation…" />
    ) : (
      <NothingToDraw unsampled={unsampled} />
    );

  const hasSpectra = drawnKind.measures === 'spectra';
  const range = sharedRange ?? ownRange;
  const about = (
    <AboutSeen
      note={note}
      hasDrawing={seen !== undefined}
      size={isSlit ? `${alongSlit?.positions.length ?? 0} positions` : sizeText(sampled)}
      pair={pair}
    />
  );
  return (
    <Picture label="The galaxy as observed">
      <ViewTabs
        label="What the maps show"
        items={isImage ? QUANTITIES.slice(0, 1) : QUANTITIES}
        value={quantity}
        onChange={setChosen}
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
        {options?.noise != null && (
          <Checkbox
            checked={drawn.showNoise}
            label="Noise"
            title="The noise of the observation, drawn once: the maps are then of the signal above it"
            onChange={drawn.setShowNoise}
          />
        )}
        <LinePick lines={observed.data?.lines ?? []} chosen={line} onChoose={setLine} />
      </ToolBar>
      <PictureBody className={styles.body}>
        <div className={styles.pictures}>
          {isSlit ? (
            <div data-stale={isStale || undefined}>
              <SlitPlane
                spectra={alongSlit}
                range={slitRange}
                colours={slitColours}
                about={about}
                picked={place}
                onPick={(position) => setPixel([position, 0])}
              />
            </div>
          ) : (
            <figure data-stale={isStale || undefined}>
              <FigureTitle title="As observed" about={about} />
              <SkyPlane
                map={map}
                range={range}
                width={width}
                psf={showPsf ? psf : null}
                sharp={showPixels || inRegions !== null}
                grid={showPixels && !inRegions}
                nameOf={
                  inRegions ? (each) => regionName(each, inRegions) : ([x, y]) => `Pixel ${x}, ${y}`
                }
                compass
                picked={cube ? (spectrum?.pixel ?? at) : null}
                onPick={hasSpectra ? setPixel : undefined}
                outline={outlines.regions}
                marked={
                  hasSpectra && inRegions && place !== null && frame
                    ? outlineOfRegion(place, inRegions, frame)
                    : undefined
                }
              />
            </figure>
          )}
          <figure data-stale={galaxy.isStale || failed !== null || undefined}>
            <FigureTitle
              title={picked ?? 'The galaxy'}
              about={<AboutGalaxy placement={placement} />}
            />
            <SkyPlane
              map={galaxy.map}
              range={sharedRange ?? galaxyRange}
              width={width}
              origin={field ? [field.centre[0], field.centre[1]] : undefined}
              compass={isSlit}
              centre={centre}
              onCentre={home ? ([x, y]) => shown.setShift([x - home[0], y - home[1]]) : undefined}
              outline={outlines.galaxy}
            />
          </figure>
          {isSlit ? (
            <div className={styles.bar}>
              {alongSlit && (
                <ColourBar range={slitRange} unit={unitText(alongSlit.unit)} {...slitColours} />
              )}
            </div>
          ) : (
            <MapBar map={map} range={range} isWide={sharedRange !== null} />
          )}
          {sharedRange === null && <MapBar map={galaxy.map} range={galaxyRange} />}
          {hasSpectra && (
            <ObservedSpectrum
              spectrum={spectrum}
              unit={cube?.unit ?? spectra?.unit ?? ''}
              lsf={lsf}
              isStale={isStale}
            />
          )}
          <GalaxyPicker
            project={project}
            shown={shown}
            galaxies={galaxies}
            fieldWidth={fieldWidth}
            hasVelocities={!isImage}
            placement={placement}
            onOpen={onOpenGalaxy}
          />
        </div>
      </PictureBody>
    </Picture>
  );
}

// The position of the galaxy before it is dragged. The test galaxy is at the centre of the field,
// and a galaxy of the project is where its parameters place it. null until the server has given
// this position.
function homeOf(
  picked: string | null,
  field: Sampled['field'],
  last: ObservedGalaxy['last'],
): Offset | null {
  if (picked === null) return field && [field.centre[0], field.centre[1]];
  if (!last || evaluatedName(last) !== picked) return null;
  const centre = last.placement?.centre;
  if (!centre) return null;
  const [dx, dy] = last.shift;
  return [centre[0] - dx, centre[1] - dy];
}

// The text for the number of pixels or regions
function sizeText({ field, inRegions }: Sampled): string {
  if (inRegions) return `${inRegions.count} region${inRegions.count === 1 ? '' : 's'}`;
  return field?.pixels ? `${field.pixels[0]} × ${field.pixels[1]} pixels` : '';
}

// The colour bar of one map or of both. Without a map, it only keeps its space.
const MapBar = ({
  map,
  range,
  isWide = false,
}: {
  map: SkyMap | undefined;
  range: ColourRange | null;
  isWide?: boolean;
}) => (
  <div className={styles.bar} data-wide={isWide || undefined}>
    {map && range && (
      <ColourBar range={range} diverging={map.colours !== 'sequential'} unit={map.unit} />
    )}
  </div>
);
