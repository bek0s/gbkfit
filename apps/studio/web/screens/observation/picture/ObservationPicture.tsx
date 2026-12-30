// The picture of an observation: a galaxy as this observation sees it, its model on
// the pixels of the observation, through its instrument, without data, beside the
// same galaxy before the observation. The two are of one size, over one field: that
// of the observation, or a zoom of it about its centre. Their colours are on one
// scale, under both, unless they do not compare: their light, which is of units of
// their own, or a galaxy out of the field.
//
// The galaxy is only for the picture, not saved: a test galaxy with a few knobs, or
// any galaxy of the project. A drag in its view moves it in both. A click on a pixel
// of a cube, on a position of a slit or on a region shows its spectrum, with the LSF
// to scale.
//
// The picture keeps its last state while the next is made, and while the observation
// or the galaxy cannot be drawn: it is then dimmed, as it is while the next is late,
// and says why beside its name, so that nothing moves or flashes, and nothing old
// passes for new.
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

// How long a map is waited for before the picture says so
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
  // Of one that takes its sampling from the data of a fit: the dataset it is drawn
  // on, and the fit that pairs them; or why it has none
  pair: FitPair | null;
  unsampled: string | null;
  hasPsf: boolean;
  // As the server draws them; null: not drawn, e.g. hidden
  psf: Ellipse | null;
  lsf: LsfShown | null;
  // Those of the project
  galaxies: string[];
  onOpenGalaxy: (name: string) => void;
}) {
  const { options, sampled, shown, observed, couldDraw, isWrong, isNoisy, placement } = drawn;
  const drawnKind = drawnKindOf(options?.type);
  const isSlit = drawnKind?.at === 'slit';
  // An image, of light alone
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

  // As the observation sees the galaxy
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

  // Before the observation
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
  // Both views are in the colours of the first, to compare them, or of both if it is
  // of regions, which can be a few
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

// Where the galaxy is without a drag: the test galaxy at the centre of the field, one
// of the project where its parameters place it, null until the server has said where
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

// How much the observation measures, in words
function sizeText({ field, inRegions }: Sampled): string {
  if (inRegions) return `${inRegions.count} region${inRegions.count === 1 ? '' : 's'}`;
  return field?.pixels ? `${field.pixels[0]} × ${field.pixels[1]} pixels` : '';
}

// The colour bar of a map, or of both; its room, while there is none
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
