// A cube, to look at: its data, or the cube of their errors or of their
// mask (its layers), one map at a time: a channel, or one of the quick
// moment maps of the data (a look, measured here; not part of the
// dataset, as its name says; unless the moments are shown elsewhere, e.g.
// of a galaxy), a tab each, the seldom seen under More, and its texts
// (e.g. the header of its file) after them; in a map panel (see MapPanel:
// as every map of the Studio). Its selection (a box of the map; a band of
// channels, dragged on the spectrum) is made to look at: the total
// spectrum is of it, and the spectrum zooms to the band; it is never kept.
// A crop (an edit of the dataset, see Edits) is outlined, by the numbers
// of the pixels where it can be set. Among the tools, the channel shown, or the mask of the moments
// (all those of a dataset of its signal alone, or else those grown by
// prep's tools from seeds above a number of times the noise); and under
// the map the spectrum of the pixel under the pointer, or of the one
// picked (a click), or else the total of the selection (or of the cube),
// with the channel marked (a click on the spectrum shows its channel; a
// drag selects a band). What the spectrum is of, and the band, are cleared
// at its head, or by Esc. The values out of the range kept are blank on
// the channel map of the data.
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { beamAt } from '@/entities/dataset/arrays';
import type { ArrayInfo } from '@/shared/api/contract';
import {
  useChannel,
  useDatasetMoments,
  useMoments,
  useSpectrum,
  type DatasetOf,
  type ErrorKind,
  type MapSource,
  type Reading,
} from '@/shared/api/queries';
import { channelCoordinate, readable, significant } from '@/shared/lib/format';
import type { SkyFrame } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import { MapField, MapPanel, SelectTools, useMapLook } from '@/shared/map/MapPanel';
import { robustRange, type Colours } from '@/shared/map/range';
import type { Region } from '@/shared/map/useZoom';
import { SpectrumPlot, valueRange } from '@/shared/plot/SpectrumPlot';
import { Button } from '@/shared/ui/button/Button';
import { IconButton } from '@/shared/ui/button/IconButton';
import { Checkbox } from '@/shared/ui/field/Checkbox';
import { NumberField, NumberInput } from '@/shared/ui/field/NumberInput';
import { Segments } from '@/shared/ui/field/Segments';
import { useEscape, useStepKeys } from '@/shared/ui/hooks/keys';
import { ClearIcon, ZoomSelectionIcon, ZoomWholeIcon } from '@/shared/ui/icons/icons';
import { Caret } from '@/shared/ui/icons/signs';
import { DropPanel } from '@/shared/ui/overlay/DropPanel';
import { Failure, Note } from '@/shared/ui/state/Note';
import { FigureTitle } from '@/shared/ui/view/FigureTitle';
import { PictureBody } from '@/shared/ui/view/Picture';
import { Stepper, ToolBar, ToolValue } from '@/shared/ui/view/ToolBar';
import { type PictureText, type ViewItem, ViewTabs } from '@/shared/ui/view/ViewTabs';
import styles from './CubeViewer.module.css';
import { LinePick, lineShown } from './LinePick';

// A cube of a dataset: its data (the first), their errors or their mask;
// its array in its file (of a map, which image of an array of several),
// the unit of its values, and, of errors, what they are
export interface Layer extends MapSource {
  key: 'data' | 'error' | 'mask';
  title: string;
  unit: string | null;
  errors?: ErrorKind;
}

type Moment = 'flux' | 'velocity' | 'dispersion' | 'skewness' | 'kurtosis' | 'h3' | 'h4';
type View = 'channel' | Moment;

// The moment maps (by order), what they are, how their colours run
// (sequential, diverging about their median, e.g. velocities, or about 0),
// and how they are measured: as moments, or by a Gauss-Hermite series
// fitted to each spectrum (h3, h4)
type Method = 'moments' | 'gauss_hermite';
const MOMENTS: { view: Moment; title: string; text: string; colours: Colours; method?: Method }[] =
  [
    {
      view: 'flux',
      title: 'Intensity',
      text: 'Moment 0: the values summed over the channels, times their width. Of values per beam (e.g. Jy/beam), a surface brightness integrated over velocity; of values per pixel, a flux',
      colours: 'sequential',
    },
    {
      view: 'velocity',
      title: 'Velocity',
      text: 'Moment 1: the mean velocity of each spectrum',
      colours: 'median',
    },
    {
      view: 'dispersion',
      title: 'Dispersion',
      text: 'Moment 2: the dispersion of the velocities of each spectrum',
      colours: 'sequential',
    },
    {
      view: 'skewness',
      title: 'Skewness',
      text: 'Moment 3 over the dispersion cubed: the asymmetry of each spectrum',
      colours: 'zero',
    },
    {
      view: 'kurtosis',
      title: 'Kurtosis',
      text: 'Moment 4 over the dispersion to the 4th, less 3 (0 for a Gaussian): the tails of each spectrum',
      colours: 'zero',
    },
    {
      view: 'h3',
      title: 'h3',
      text: 'Of a Gauss-Hermite series fitted to each spectrum: its asymmetry (0 for a Gaussian)',
      colours: 'zero',
      method: 'gauss_hermite',
    },
    {
      view: 'h4',
      title: 'h4',
      text: 'Of a Gauss-Hermite series fitted to each spectrum: peaked (above 0) or flat-topped (below 0)',
      colours: 'zero',
      method: 'gauss_hermite',
    },
  ];

// (those of the segments, and those of the menu beside them)
const FIRST_MOMENTS = MOMENTS.slice(0, 3);
const MORE_MOMENTS = MOMENTS.slice(3);

// The signal-to-noise ratio of the mask of the moments, at first (see the
// server's views)
export const SNR = 5;

// How often (ms) the spectrum of the pixel under the pointer is updated
const HOVER = 40;

// The fewest pixels a side of the window of a zoomed map has
const LEAST = 8;

export function CubeViewer({
  layers,
  shape,
  selection,
  band,
  crop = null,
  onCrop,
  cropChannels = null,
  kept = null,
  onSelection,
  onBand,
  texts,
  tools,
  frame = null,
  beam = null,
  noiseless = false,
  moments: which = 'all',
  reading = null,
  dataset = null,
  lines = [],
  vsys = null,
}: {
  layers: Layer[];
  // Its shape in the order of the model (x, y, then its channels)
  shape: number[];
  // The selection (a region of pixels, a band of channels, from 0 and
  // inclusive; null: none), and how it changes
  selection: Region | null;
  band: [number, number] | null;
  onSelection: (selection: Region | null) => void;
  onBand: (band: [number, number] | null) => void;
  // The crops of the dataset, outlined (null: none), how a drag of the
  // corners of that of the map changes it (none: the cube is not cropped),
  // and the range of the values kept
  crop?: Region | null;
  onCrop?: (crop: Region) => void;
  cropChannels?: [number, number] | null;
  kept?: [number | null, number | null] | null;
  // Its texts, and what the tools begin with (e.g. a toggle)
  texts?: PictureText[];
  tools?: ReactNode;
  // The pixels of the map on the sky (none: not known)
  frame?: SkyFrame | null;
  // The beam of its data, drawn on its maps
  beam?: ArrayInfo['beam'];
  // Whether it is a model without noise (e.g. a render of a galaxy): its
  // moments are of all its voxels at first, and are not of a dataset
  noiseless?: boolean;
  // Which of its quick moment maps can be shown: all, those above the
  // dispersion alone (where the others are shown another way, e.g. the
  // maps of a galaxy), or none
  moments?: 'all' | 'higher' | 'none';
  // How its spectral axis is read, by every view of it (e.g. as velocities
  // of the rest of its dataset; none: as its file says)
  reading?: Reading | null;
  // The dataset it is of, whose moments are of its values as a fit has them
  // (none: of the cube as it is in its file)
  dataset?: DatasetOf | null;
  // The lines in it, if they are known, which its moments are about, one
  // at a time
  lines?: string[];
  // The systemic velocity of its galaxy, if known (km/s): the middle of the
  // colours of its velocities
  vsys?: number | null;
}) {
  const [nx, ny, nchannels] = shape;
  // (the text shown, by its key; null: a view)
  const [text, setText] = useState<string | null>(null);
  const [layerKey, setLayerKey] = useState<Layer['key']>('data');
  const [view, setView] = useState<View>('channel');
  // (within the cube: one made again can have fewer channels, e.g. a render)
  const [picked, setChannel] = useState(Math.floor(nchannels / 2));
  const channel = Math.min(picked, nchannels - 1);
  // The pixel picked (none: the total spectrum is shown)
  const [pixel, setPixel] = useState<[number, number] | null>(null);
  const [snr, setSnr] = useState(noiseless ? 0 : SNR);
  const [line, setLine] = useState<string | null>(null);
  // The window of the spectrum shown (first and last channel; null: all)
  const [zoomedSpectrum, setSpectrumZoom] = useState<[number, number] | null>(null);
  const spectrumZoom =
    zoomedSpectrum !== null && zoomedSpectrum[1] < nchannels ? zoomedSpectrum : null;
  // Whether the range of the values of the spectrum is its own (autoscale),
  // or else the ends typed (from those it had as autoscale was turned off)
  const [autoscale, setAutoscale] = useState(true);
  const [limits, setLimits] = useState<[string, string]>(['', '']);
  // The pixel under the pointer, whose spectrum shows while it hovers
  // (updated at most every HOVER ms, the latest kept)
  const [hover, setHover] = useState<[number, number] | null>(null);
  const hoverNext = useRef<[number, number] | null>(null);
  const hoverTimer = useRef<number | null>(null);
  const hoverAt = (at: [number, number] | null) => {
    hoverNext.current = at;
    if (at === null) {
      if (hoverTimer.current !== null) window.clearTimeout(hoverTimer.current);
      hoverTimer.current = null;
      setHover(null);
    } else if (hoverTimer.current === null) {
      hoverTimer.current = window.setTimeout(() => {
        hoverTimer.current = null;
        const next = hoverNext.current;
        setHover((now) =>
          now !== null && next !== null && now[0] === next[0] && now[1] === next[1] ? now : next,
        );
      }, HOVER);
    }
  };
  // (the spectrum of the pixel hovered, or else of that picked, or else the
  // total of the selection or of the cube)
  const shownPixel = hover ?? pixel;
  // (a layer gone, the data; the moments are of the data alone)
  const layer = layers.find((l) => l.key === layerKey) ?? layers[0];
  const data = layers[0];
  const withMoments = which !== 'none';
  const shown: View = withMoments && layer.key === 'data' ? view : 'channel';
  const ofData = layer.key === 'data';
  const plane = useChannel(layer.path, layer.hdu, channel, reading);
  const method = MOMENTS.find((m) => m.view === shown)?.method ?? 'moments';
  // (the moments of the channels selected, or else of those of the crop)
  const channels = band ?? cropChannels;
  const ofFile = useMoments(
    data.path,
    data.hdu,
    snr,
    shown !== 'channel' && dataset === null,
    method,
    reading,
    lineShown(lines, line),
    channels,
  );
  const ofDataset = useDatasetMoments(shown !== 'channel' ? dataset : null, snr, method, channels);
  const moments = dataset ? ofDataset : ofFile;
  const momentMaps = dataset ? ofDataset.data?.maps : ofFile.data;
  const isSignalAlone = dataset !== null && ofDataset.data?.isSignalAlone === true;
  const spectrum = useSpectrum(
    layer.path,
    layer.hdu,
    shownPixel,
    selection,
    reading,
    true,
    layer.errors ?? null,
  );
  // (a model without noise starts at the brightest channel of its total
  // spectrum, as its middle one may hold none of its light, e.g. between
  // two lines; once, before a channel is picked)
  const started = useRef(!noiseless);
  useEffect(() => {
    if (started.current || !spectrum.data || shownPixel !== null || selection !== null) return;
    started.current = true;
    const values = spectrum.data.values;
    let peak = 0;
    for (let c = 1; c < values.length; c++)
      if ((values[c] ?? -Infinity) > (values[peak] ?? -Infinity)) peak = c;
    setChannel(peak);
  }, [spectrum.data, shownPixel, selection]);
  // The text of a channel (its number, from 0 as pixels are, and its
  // coordinate) and of a band of channels (their coordinates, or numbers
  // if unknown)
  const spectralOf = (c: number) =>
    spectrum.data?.spectral ? channelCoordinate(spectrum.data.spectral, c) : undefined;
  const spectralUnit = unitText(spectrum.data?.unit);
  const channelText = (c: number) => {
    const at = spectralOf(c);
    return at === undefined ? String(c) : `${c}, ${readable(at, 4)} ${spectralUnit}`;
  };
  const bandText = ([c0, c1]: [number, number]) => {
    const [a, b] = [spectralOf(c0), spectralOf(c1)];
    return a === undefined || b === undefined
      ? `channels ${c0}–${c1}`
      : `${readable(Math.min(a, b), 4)}–${readable(Math.max(a, b), 4)} ${spectralUnit}`;
  };
  // The range of the values of the spectrum shown (autoscale), as the fields
  // show it, and the one typed (null: not a range)
  const autoRange = spectrum.data
    ? (valueRange(spectrum.data.values, spectrumZoom).map((end) => significant(end, 3)) as [
        string,
        string,
      ])
    : (['', ''] as [string, string]);
  const typedRange = ((): [number, number] | null => {
    const [low, high] = limits.map((text) => (text.trim() === '' ? NaN : Number(text)));
    return Number.isFinite(low) && Number.isFinite(high) && high > low ? [low, high] : null;
  })();
  const colours =
    (shown === 'velocity' ? vsys : null) ??
    MOMENTS.find((m) => m.view === shown)?.colours ??
    'sequential';
  const measured = shown === 'channel' ? plane.data?.values : momentMaps?.get(shown);
  // (moments of no voxel: no map, but why)
  const isEmpty = shown !== 'channel' && measured !== undefined && measured.every(Number.isNaN);
  const map = isEmpty ? undefined : measured;
  // (the mask, 0 to 1; the other cubes over the range of their values)
  const range: [number, number] = (shown !== 'channel'
    ? map && robustRange(map, colours)
    : layer.key === 'mask'
      ? [0, 1]
      : plane.data?.range) ?? [0, 1];
  const error = shown === 'channel' ? plane.error : moments.error;
  const look = useMapLook([ny, nx], frame, {
    selection,
    onSelection: (region) => {
      // (the spectrum then of the selection)
      setPixel(null);
      onSelection(region);
    },
  });
  // (the channels stepped through: of the window of the spectrum)
  const [firstShown, lastShown] = spectrumZoom ?? [0, nchannels - 1];
  const step = (by: number) =>
    setChannel((c) => Math.min(lastShown, Math.max(firstShown, Math.min(c, nchannels - 1) + by)));
  useStepKeys(shown === 'channel' ? step : null);
  // (Esc clears the pixel picked and the band; the map, its selection)
  useEscape(() => {
    onBand(null);
    setPixel(null);
  });
  // (a channel shown, as the spectrum picks it: its map)
  const showChannel = (picked: number) => {
    setChannel(picked);
    setView('channel');
  };
  // (all the channels, and the range of their values: autoscale)
  const showWholeSpectrum = () => {
    setSpectrumZoom(null);
    setAutoscale(true);
  };
  // Zoom the spectrum about a channel by a factor, keeping it where it is;
  // out to all the channels, the window is none
  const zoomSpectrum = (at: number, factor: number) => {
    const [c0, c1] = spectrumZoom ?? [0, nchannels - 1];
    const n = Math.min(nchannels, Math.max(LEAST, Math.round((c1 - c0 + 1) / factor)));
    if (n >= nchannels) return setSpectrumZoom(null);
    const first = Math.min(
      nchannels - n,
      Math.max(0, Math.round(at - ((at - c0) * n) / (c1 - c0 + 1))),
    );
    setSpectrumZoom([first, first + n - 1]);
  };
  const isMoment = shown !== 'channel';
  // (its views, the first with a tab of their own)
  const views = useMemo<ViewItem<View>[]>(
    () => [
      { value: 'channel', label: 'Channel', title: 'One channel of the cube at a time' },
      ...(which === 'all' ? FIRST_MOMENTS : []).map((m) => ({
        value: m.view,
        label: m.title,
        disabled: !ofData,
        title: ofData ? `≈ ${m.text}` : 'The moments are of the data',
      })),
    ],
    [which, ofData],
  );
  const mapTitle = isMoment ? MOMENTS.find((m) => m.view === shown)!.title : 'Channel';
  const shownText = texts?.find(({ key }) => key === text);
  return (
    <>
      <ViewTabs<View>
        label="Views of the cube"
        items={views}
        more={
          withMoments
            ? MORE_MOMENTS.map((m) => ({
                value: m.view,
                label: m.title,
                description: m.text,
                disabled: !ofData,
              }))
            : []
        }
        value={shown}
        onChange={(next) => {
          setText(null);
          setView(next);
        }}
        texts={texts}
        text={shownText?.key ?? null}
        onText={setText}
      />
      {shownText ? (
        shownText.content
      ) : (
        <>
          <ToolBar
            end={
              <>
                <MapField look={look} />
                <DropPanel
                  label="How the spectrum is shown"
                  position="bottom-end"
                  width={310}
                  className={styles.display}
                  target={
                    <Button kind="framed" title="How the spectrum is shown">
                      Display
                      <Caret />
                    </Button>
                  }
                >
                  {() => (
                    <>
                      <h3>Spectrum</h3>
                      <Checkbox
                        checked={autoscale}
                        label="Autoscale"
                        title="The range of the values is that of the spectrum shown; off, it is the one typed"
                        onChange={(on) => {
                          // (turned off: the ends typed start from those shown)
                          if (!on) setLimits(autoRange);
                          setAutoscale(on);
                        }}
                      />
                      <div className={styles.range}>
                        From
                        <NumberField
                          value={autoscale ? autoRange[0] : limits[0]}
                          disabled={autoscale}
                          label="The bottom of the values shown"
                          onChange={(low) => setLimits([low, limits[1]])}
                        />
                        to
                        <NumberField
                          value={autoscale ? autoRange[1] : limits[1]}
                          disabled={autoscale}
                          label="The top of the values shown"
                          onChange={(high) => setLimits([limits[0], high])}
                        />
                        {layer.unit && <span>{unitText(layer.unit)}</span>}
                      </div>
                    </>
                  )}
                </DropPanel>
              </>
            }
          >
            {tools}
            {layers.length > 1 && (
              <Segments
                options={layers.map((l) => ({ value: l.key, label: l.title }))}
                value={layer.key}
                onChange={setLayerKey}
                label="The cube shown"
              />
            )}
            {isMoment ? (
              <>
                <LinePick lines={lines} chosen={line} onChoose={setLine} />
                {!isSignalAlone && (
                  <ToolValue title="The moments are of the voxels connected to those above this many times the noise (their errors, or without them, measured), down to half of it, in the larger regions (0: all of them)">
                    Signal from
                    <NumberInput
                      value={snr}
                      label="The signal-to-noise ratio of the mask of the moments"
                      valid={(x) => Number.isFinite(x) && x >= 0}
                      allowed="0 or more"
                      settled
                      onChange={setSnr}
                    />
                    σ
                  </ToolValue>
                )}
              </>
            ) : (
              <Stepper
                text={
                  spectralOf(channel) === undefined
                    ? `Channel ${channel}`
                    : `${readable(spectralOf(channel)!, 4)} ${spectralUnit}`
                }
                before="The channel before (←)"
                after="The next channel (→)"
                onBefore={channel > firstShown ? () => step(-1) : undefined}
                onAfter={channel < lastShown ? () => step(1) : undefined}
              />
            )}
            <SelectTools look={look} />
          </ToolBar>
          <PictureBody>
            <MapPanel
              look={look}
              title={mapTitle}
              about={
                isMoment ? (
                  <span
                    title={
                      isSignalAlone
                        ? 'Measured here from the cube. The dataset keeps its signal alone (e.g. by the mask of its light, or without noise): it is of all its voxels'
                        : noiseless
                          ? 'Measured here from the cube'
                          : 'Measured here from the cube; the dataset stays a cube'
                    }
                  >
                    ≈ quick look{channels !== null && `, ${bandText(channels)}`}
                  </span>
                ) : (
                  `number ${channelText(channel)}`
                )
              }
              values={map ?? null}
              range={range}
              diverging={colours !== 'sequential'}
              unit={mapUnit(shown, layer.unit)}
              stretchKey={`${layer.key}/${shown}`}
              beam={beamAt(beam, isMoment ? null : channel)}
              kept={!isMoment && ofData ? kept : null}
              mark={pixel ?? undefined}
              onPick={(x, y) => setPixel([x, y])}
              onHover={hoverAt}
              outline={crop}
              onOutline={onCrop}
              numbers={onCrop !== undefined}
              label={
                isMoment
                  ? `The ${shown} map of the data`
                  : `A channel of the ${layer.title.toLowerCase()}`
              }
              note={
                error ? (
                  <Failure>{error.message}</Failure>
                ) : isEmpty ? (
                  <Note>
                    {snr === 0 || isSignalAlone ? 'No signal' : `No signal above ${snr}σ`}
                  </Note>
                ) : isMoment && moments.isPending ? (
                  <Note>
                    {method === 'gauss_hermite'
                      ? 'Fitting a Gauss-Hermite series to each spectrum…'
                      : 'Measuring the moments of the cube…'}
                  </Note>
                ) : null
              }
            />
            <div className="spectrum-figure">
              {/* (what the spectrum is of, and the unit of its values: of a
                  pixel hovered or picked, or else the sum of the pixels of
                  the selection or of the cube; a picked pixel can go) */}
              <FigureTitle
                title={
                  <span
                    title={
                      hover !== null
                        ? 'The pixel under the pointer (a click keeps it)'
                        : pixel !== null
                          ? 'The pixel picked'
                          : 'The sum of the pixels in each channel (the pointer over the map shows a pixel)'
                    }
                  >
                    {layer.key !== 'data' && `${layer.title}, `}
                    {shownPixel !== null
                      ? `Pixel ${shownPixel[0]}, ${shownPixel[1]}`
                      : selection === null
                        ? 'Whole field'
                        : 'Selection'}
                  </span>
                }
                about={[shownPixel === null && 'sum', unitText(layer.unit)]
                  .filter(Boolean)
                  .join(', ')}
                end={
                  <>
                    <IconButton
                      size="small"
                      label="Zoom to the selected channels (the wheel zooms about the pointer)"
                      disabled={band === null}
                      onClick={() => band && setSpectrumZoom(band)}
                    >
                      <ZoomSelectionIcon />
                    </IconButton>
                    <IconButton
                      size="small"
                      label="The whole spectrum, and its values"
                      disabled={spectrumZoom === null && autoscale}
                      onClick={showWholeSpectrum}
                    >
                      <ZoomWholeIcon />
                    </IconButton>
                  </>
                }
              >
                {hover === null && pixel !== null && (
                  <IconButton
                    size="small"
                    label="Clear the pixel picked (Esc)"
                    onClick={() => setPixel(null)}
                  >
                    <ClearIcon />
                  </IconButton>
                )}
                {band !== null && (
                  <>
                    <span title="The channels selected on the spectrum">{bandText(band)}</span>
                    <IconButton
                      size="small"
                      label="Clear the channels (Esc)"
                      onClick={() => onBand(null)}
                    >
                      <ClearIcon />
                    </IconButton>
                  </>
                )}
              </FigureTitle>
              {spectrum.error && <Failure>{spectrum.error.message}</Failure>}
              {spectrum.data && (
                <SpectrumPlot
                  values={spectrum.data.values}
                  spectral={spectrum.data.spectral}
                  unit={unitText(spectrum.data.unit)}
                  channel={channel}
                  band={band}
                  marked={cropChannels}
                  onPick={showChannel}
                  onScrub={showChannel}
                  onReveal={(c) => {
                    // (the window moved to have it in its middle, as wide)
                    if (spectrumZoom === null) return;
                    const n = spectrumZoom[1] - spectrumZoom[0] + 1;
                    const first = Math.min(nchannels - n, Math.max(0, c - Math.floor(n / 2)));
                    setSpectrumZoom([first, first + n - 1]);
                  }}
                  menu={(at) => [
                    ...(band
                      ? [
                          {
                            label: 'Zoom to the selected channels',
                            onClick: () => setSpectrumZoom(band),
                          },
                        ]
                      : []),
                    ...(spectrumZoom
                      ? [
                          { label: 'Zoom out', onClick: () => zoomSpectrum(at, 0.5) },
                          { label: 'The whole spectrum', onClick: showWholeSpectrum },
                        ]
                      : []),
                  ]}
                  onBand={onBand}
                  window={spectrumZoom}
                  limits={autoscale ? null : typedRange}
                  onZoom={zoomSpectrum}
                />
              )}
            </div>
          </PictureBody>
        </>
      )}
    </>
  );
}

// The unit of a map, from that of the values of the cube
export function mapUnit(view: View, unit: string | null): string {
  if (view === 'channel') return unitText(unit);
  if (view === 'flux') return unit ? `${unitText(unit)} km/s` : 'km/s';
  if (view === 'velocity' || view === 'dispersion') return 'km/s';
  return '';
}
