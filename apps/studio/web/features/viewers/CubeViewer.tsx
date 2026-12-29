// A cube, to look at: its data, their errors or their mask, one map at a time:
// a channel, or a moment of the data, a tab each, the seldom seen under More,
// and its texts, e.g. the header of its file, after them; and under the map the
// spectrum of the pixel under the pointer, or of the one picked, or else the
// total of the selection or of the cube, with the channel marked.
//
// Its moments are a look, measured from the cube, not part of the dataset. Its
// selection (a box of the map, a band of the channels) is made to look at and
// is never kept; a crop, an edit of the dataset, is outlined, by the numbers of
// the pixels where it can be set.
import { useThrottledState } from '@mantine/hooks';
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { beamAt, type ArrayBeam } from '@/entities/dataset/arrays';
import {
  FIRST_MOMENTS,
  lineShown,
  MOMENTS,
  MOMENTS_SNR,
  SHAPE_MOMENTS,
  unitOfMoment,
  type Moment,
} from '@/entities/dataset/moments';
import type { MomentName, Reading } from '@/shared/api/contract';
import type { DatasetOf } from '@/shared/api/queries';
import type { SkyFrame } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import { MapPanel } from '@/shared/map/MapPanel';
import { MapField, SelectTools } from '@/shared/map/MapTools';
import { Marks, PixelMark } from '@/shared/map/Marks';
import { type Pixel, type Region } from '@/shared/map/pixels';
import { robustRange } from '@/shared/map/range';
import { useMapLook } from '@/shared/map/useMapLook';
import type { Band } from '@/shared/plot/channels';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { Segments } from '@/shared/ui/field/Segments';
import { useEscape, useStepKeys } from '@/shared/ui/hooks/keys';
import { Failure, Note } from '@/shared/ui/state/Note';
import { PictureBody } from '@/shared/ui/view/Picture';
import { Stepper, ToolBar, ToolValue } from '@/shared/ui/view/ToolBar';
import { type PictureText, type ViewItem, ViewTabs } from '@/shared/ui/view/ViewTabs';
import { channelTexts } from './cube/channels';
import { SpectrumDisplay, useSpectrumRange } from './cube/SpectrumDisplay';
import { SpectrumFigure } from './cube/SpectrumFigure';
import { useSpectrumWindow } from './cube/useSpectrumWindow';
import type { Layer } from './layers';
import { LinePick } from './LinePick';
import { useCubeChannel, useCubeMoment, useCubeSpectrum } from './reads';

type View = 'channel' | MomentName;

// How often the spectrum of the pixel under the pointer is updated (ms)
const HOVER_MS = 40;

export function CubeViewer({
  layers,
  shape: [nx, ny, nchannels],
  selection,
  onSelection,
  band,
  onBand,
  crop = null,
  onCrop,
  cropChannels = null,
  kept = null,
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
  // In the order of the model: x, y, then the channels
  shape: number[];
  // The pixels and the channels selected (null: none)
  selection: Region | null;
  onSelection: (selection: Region | null) => void;
  band: Band | null;
  onBand: (band: Band | null) => void;
  // The crops of the dataset (null: none), how a drag of the corners of that of
  // the map changes it (none: the cube is not cropped), and the range of the
  // values it keeps, out of which the channels of the data are blank
  crop?: Region | null;
  onCrop?: (crop: Region) => void;
  cropChannels?: Band | null;
  kept?: [number | null, number | null] | null;
  // Its texts, and what the tools begin with (e.g. a toggle)
  texts?: PictureText[];
  tools?: ReactNode;
  // The pixels of the map on the sky (null: not known)
  frame?: SkyFrame | null;
  // The beam of its data, drawn on its maps
  beam?: ArrayBeam | null;
  // Whether it is a model without noise (e.g. a render of a galaxy): its
  // moments are of all its voxels at first, and are not of a dataset
  noiseless?: boolean;
  // Which of its moments can be shown: all, those above the dispersion alone
  // (where the others are shown another way), or none
  moments?: 'all' | 'higher' | 'none';
  // How its spectral axis is read (null: as its file says)
  reading?: Reading | null;
  // The dataset it is of, whose moments are of its values as a fit has them
  dataset?: DatasetOf | null;
  // The lines in it, if they are known
  lines?: string[];
  // The systemic velocity of its galaxy, if known (km/s): the middle of the
  // colours of its velocities
  vsys?: number | null;
}) {
  // The text shown, by its key (null: a view)
  const [text, setText] = useState<string | null>(null);
  const shownText = texts?.find(({ key }) => key === text);

  // What is shown: a layer (one gone, the data), and of the data, a moment
  const [layerKey, setLayerKey] = useState<Layer['key']>('data');
  const [data] = layers;
  const layer = layers.find(({ key }) => key === layerKey) ?? data;
  const isData = layer.key === 'data';
  const [view, setView] = useState<View>('channel');
  const tabs = useMomentTabs(which, isData);
  const moment = which !== 'none' && isData ? MOMENTS.find(({ key }) => key === view) : undefined;

  // The pixel picked, and that under the pointer, whose spectrum shows while it
  // hovers
  const [picked, pick] = useState<Pixel | null>(null);
  const [hover, setHover] = useThrottledState<Pixel | null>(null, HOVER_MS);
  const pixel = hover ?? picked;
  const { spectrum, error: noSpectrum } = useCubeSpectrum({ layer, reading }, pixel, selection);

  const window = useSpectrumWindow(nchannels);
  const range = useSpectrumRange(spectrum?.values, window.shown);
  // One made again can have fewer channels, e.g. a render
  const [chosen, setChannel] = useState(Math.floor(nchannels / 2));
  const channel = Math.min(chosen, nchannels - 1);
  const step = (by: number) =>
    setChannel((now) =>
      Math.min(window.last, Math.max(window.first, Math.min(now, nchannels - 1) + by)),
    );
  useStepKeys(moment ? null : step);
  // A model without noise starts at its brightest channel, once, as the middle
  // one may hold none of its light, e.g. between two lines
  const isStarted = useRef(!noiseless);
  useEffect(() => {
    if (isStarted.current || !spectrum || pixel !== null || selection !== null) return;
    isStarted.current = true;
    setChannel(brightestOf(spectrum.values));
  }, [spectrum, pixel, selection]);
  const says = channelTexts(spectrum);

  // The map: a channel, or a moment of the channels selected, or else of those
  // that the crop keeps
  const [snr, setSnr] = useState(noiseless ? 0 : MOMENTS_SNR);
  const [line, setLine] = useState<string | null>(null);
  const channels = band ?? cropChannels;
  const plane = useCubeChannel({ layer, reading }, channel);
  const measured = useCubeMoment({ layer: data, reading }, dataset, moment, {
    snr,
    line: lineShown(lines, line),
    channels,
  });
  const { isSignalAlone } = measured;
  const map = moment ? measured : plane;
  const isEmpty = moment !== undefined && map.values?.every(Number.isNaN) === true;
  const values = isEmpty ? undefined : map.values;
  const colours = (moment?.key === 'moment1' ? vsys : null) ?? moment?.colours ?? 'sequential';
  const colourRange = moment
    ? values && robustRange(values, colours)
    : layer.key === 'mask'
      ? ([0, 1] satisfies [number, number])
      : plane.range;
  const look = useMapLook([ny, nx], frame, {
    selection,
    onSelection: (region) => {
      // The spectrum is then of the selection
      pick(null);
      onSelection(region);
    },
  });
  useEscape(() => {
    onBand(null);
    pick(null);
  });

  return (
    <>
      <ViewTabs<View>
        label="Views of the cube"
        {...tabs}
        value={moment?.key ?? 'channel'}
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
                <SpectrumDisplay range={range} unit={unitText(layer.unit)} />
              </>
            }
          >
            {tools}
            {layers.length > 1 && (
              <Segments
                options={layers.map(({ key, title }) => ({ value: key, label: title }))}
                value={layer.key}
                onChange={setLayerKey}
                label="The cube shown"
              />
            )}
            {moment ? (
              <>
                <LinePick lines={lines} chosen={line} onChoose={setLine} />
                {!isSignalAlone && <SignalFrom snr={snr} onChange={setSnr} />}
              </>
            ) : (
              <Stepper
                text={says.coordinate(channel) ?? `Channel ${channel}`}
                before="The channel before (←)"
                after="The next channel (→)"
                onBefore={channel > window.first ? () => step(-1) : undefined}
                onAfter={channel < window.last ? () => step(1) : undefined}
              />
            )}
            <SelectTools look={look} />
          </ToolBar>
          <PictureBody>
            <MapPanel
              look={look}
              title={moment?.title ?? 'Channel'}
              about={
                moment ? (
                  <span title={measuredText(isSignalAlone, noiseless)}>
                    ≈ quick look{channels !== null && `, ${says.band(channels)}`}
                  </span>
                ) : (
                  `number ${says.channel(channel)}`
                )
              }
              map={
                values
                  ? {
                      values,
                      unit: moment ? unitOfMoment(moment.key, layer.unit) : unitText(layer.unit),
                    }
                  : null
              }
              colours={{
                range: colourRange ?? [0, 1],
                diverging: colours !== 'sequential',
                stretchKey: `${layer.key}/${moment?.key ?? 'channel'}`,
              }}
              mask={!moment && isData ? { kept } : undefined}
              beam={beamAt(beam, moment ? null : channel)}
              crop={crop}
              onCrop={onCrop}
              onPick={pick}
              onHover={setHover}
              label={
                moment
                  ? `The ${moment.title.toLowerCase()} map of the data`
                  : `A channel of the ${layer.title.toLowerCase()}`
              }
              fallback={
                map.error ? (
                  <Failure>{map.error.message}</Failure>
                ) : isEmpty ? (
                  <Note>
                    {snr === 0 || isSignalAlone ? 'No signal' : `No signal above ${snr}σ`}
                  </Note>
                ) : moment && map.isPending ? (
                  <Note>{WAITS[moment.method]}</Note>
                ) : null
              }
            >
              {picked && (
                <Marks>
                  <PixelMark at={picked} />
                </Marks>
              )}
            </MapPanel>
            <SpectrumFigure
              title={
                <SpectrumTitle
                  layer={layer}
                  hover={hover}
                  picked={picked}
                  isOfSelection={selection !== null}
                />
              }
              about={[pixel === null && 'sum', unitText(layer.unit)].filter(Boolean).join(', ')}
              onClearPixel={hover === null && picked !== null ? () => pick(null) : undefined}
              spectrum={spectrum}
              error={noSpectrum}
              texts={says}
              channel={channel}
              onChannel={(next) => {
                setChannel(next);
                setView('channel');
              }}
              band={band}
              onBand={onBand}
              crop={cropChannels}
              window={window}
              range={range}
            />
          </PictureBody>
        </>
      )}
    </>
  );
}

function brightestOf(values: (number | null)[]): number {
  return values.reduce<number>(
    (peak, value, i) => ((value ?? -Infinity) > (values[peak] ?? -Infinity) ? i : peak),
    0,
  );
}

// The tabs of a cube: a channel and the first moments, with the others under
// More (isData: the moments are of the data alone)
function useMomentTabs(which: 'all' | 'higher' | 'none', isData: boolean) {
  return useMemo<{ items: ViewItem<View>[]; more: ViewItem<View>[] }>(() => {
    const itemOf = ({ key, title }: Moment) => ({ value: key, label: title, disabled: !isData });
    return {
      items: [
        { value: 'channel', label: 'Channel', title: 'One channel of the cube at a time' },
        ...(which === 'all' ? FIRST_MOMENTS : []).map((moment) => ({
          ...itemOf(moment),
          title: isData ? `≈ ${moment.about}` : 'The moments are of the data',
        })),
      ],
      more: (which === 'none' ? [] : SHAPE_MOMENTS).map((moment) => ({
        ...itemOf(moment),
        description: moment.about,
      })),
    };
  }, [which, isData]);
}

const WAITS: Record<Moment['method'], string> = {
  moments: 'Measuring the moments of the cube…',
  gauss_hermite: 'Fitting a Gauss-Hermite series to each spectrum…',
};

// What the maps of the moments are, in full
function measuredText(isSignalAlone: boolean, noiseless: boolean): string {
  if (isSignalAlone)
    return 'Measured here from the cube. The dataset keeps its signal alone (e.g. by the mask of its light, or without noise): it is of all its voxels';
  return `Measured here from the cube${noiseless ? '' : '; the dataset stays a cube'}`;
}

// The noise above which the moments are of the voxels
function SignalFrom({ snr, onChange }: { snr: number; onChange: (snr: number) => void }) {
  return (
    <ToolValue title="The moments are of the voxels connected to those above this many times the noise (their errors, or without them, measured), down to half of it, in the larger regions (0: all of them)">
      Signal from
      <NumberInput
        value={snr}
        label="The signal-to-noise ratio of the mask of the moments"
        valid={(x) => Number.isFinite(x) && x >= 0}
        allowed="0 or more"
        settled
        onChange={onChange}
      />
      σ
    </ToolValue>
  );
}

// What the spectrum is of
function SpectrumTitle({
  layer,
  hover,
  picked,
  isOfSelection,
}: {
  layer: Layer;
  hover: Pixel | null;
  picked: Pixel | null;
  isOfSelection: boolean;
}) {
  const pixel = hover ?? picked;
  const about =
    hover !== null
      ? 'The pixel under the pointer (a click keeps it)'
      : picked !== null
        ? 'The pixel picked'
        : 'The sum of the pixels in each channel (the pointer over the map shows a pixel)';
  return (
    <span title={about}>
      {layer.key !== 'data' && `${layer.title}, `}
      {pixel !== null
        ? `Pixel ${pixel[0]}, ${pixel[1]}`
        : isOfSelection
          ? 'Selection'
          : 'Whole field'}
    </span>
  );
}
