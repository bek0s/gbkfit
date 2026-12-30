// The viewer of one cube: its data, its errors or its mask, as one map at a time. A tab shows a
// channel or a moment of the data, with the rarer moments under More, and other tabs show texts,
// e.g. the header of the file. Below the map is the spectrum of the pixel under the pointer, of the
// picked pixel, or the sum over the selection or the whole cube.
//
// The moments are measured here for a look. They are not part of the dataset, and the selected box
// and channels are not saved. A crop is an edit of the dataset: it has an outline, and where the
// user can change it, the numbers of its edge pixels.
import { useThrottledState } from '@mantine/hooks';
import { useMemo, useState, type ReactNode } from 'react';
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
import type { DatasetSource, MomentName } from '@/shared/api/contract';
import type { SkyFrame } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import { useFirst } from '@/shared/lib/useFirst';
import { MapPanel } from '@/shared/map/MapPanel';
import { Marks, PixelMark } from '@/shared/map/Marks';
import { type Pixel, type Region } from '@/shared/map/pixels';
import { robustRange } from '@/shared/map/range';
import { useMapLook } from '@/shared/map/useMapLook';
import type { Band } from '@/shared/plot/channels';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { useEscape, useStepKeys } from '@/shared/ui/hooks/keys';
import { Failure, Note } from '@/shared/ui/state/Note';
import { PictureBody } from '@/shared/ui/view/Picture';
import { Stepper, ToolValue } from '@/shared/ui/view/ToolBar';
import type { PictureText, ViewItem } from '@/shared/ui/view/ViewTabs';
import { channelTexts } from './cube/channels';
import { SpectrumDisplay, useSpectrumRange } from './cube/SpectrumDisplay';
import { SpectrumFigure } from './cube/SpectrumFigure';
import { useSpectrumWindow } from './cube/useSpectrumWindow';
import { type Layer, useLayer } from './layers';
import { LinePick } from './LinePick';
import { useCubeMoment, useCubeSpectrum, usePlane } from './reads';
import { ViewerFrame, ViewerTools } from './ViewerFrame';

type View = 'channel' | MomentName;

// The least time between two spectra while the pointer moves (ms)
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
  dataset = null,
  lines = [],
  vsys = null,
}: {
  layers: Layer[];
  // The numbers of pixels and channels, in the order x, y, channel
  shape: number[];
  // The selected pixels and the selected channels; null if none are selected
  selection: Region | null;
  onSelection: (selection: Region | null) => void;
  band: Band | null;
  onBand: (band: Band | null) => void;
  // The edits of the dataset.
  //
  // crop, cropChannels: The pixels and the channels that the dataset keeps; null for all.
  // onCrop: Take the crop that the user drags. Without this function the crop cannot be dragged.
  // kept: The range of values that the dataset keeps. Other values are blank on the data.
  crop?: Region | null;
  onCrop?: (crop: Region) => void;
  cropChannels?: Band | null;
  kept?: [number | null, number | null] | null;
  // Tabs with texts, and the first tools of the bar, e.g. a toggle
  texts?: PictureText[];
  tools?: ReactNode;
  // The position of the pixels on the sky; null if it is not known
  frame?: SkyFrame | null;
  // The beam of the data, drawn on the maps
  beam?: ArrayBeam | null;
  // Whether the cube is a model without noise, e.g. a render of a galaxy. Its moments then use all
  // voxels by default, and are not those of a dataset.
  noiseless?: boolean;
  // The moments that have a tab: all, only those above the dispersion because another view shows
  // the first ones, or none
  moments?: 'all' | 'higher' | 'none';
  // The dataset that the cube belongs to. The moments then use the same values as a fit.
  dataset?: DatasetSource | null;
  // The spectral lines in the cube, if they are known
  lines?: string[];
  // The systemic velocity of the galaxy (km/s), which is the middle of the colours of a velocity
  // map; null if it is not known
  vsys?: number | null;
}) {
  // The layer that is shown, and for the data also the view: a channel or a moment
  const [layer, setLayer] = useLayer(layers);
  const isData = layer.key === 'data';
  const [view, setView] = useState<View>('channel');
  const tabs = useMomentTabs(which, isData);
  const moment = which !== 'none' && isData ? MOMENTS.find(({ key }) => key === view) : undefined;

  // The picked pixel, and the pixel under the pointer, whose spectrum is shown first
  const [picked, pick] = useState<Pixel | null>(null);
  const [hover, setHover] = useThrottledState<Pixel | null>(null, HOVER_MS);
  const pixel = hover ?? picked;
  const { spectrum, error: noSpectrum } = useCubeSpectrum(layer, pixel, selection);

  const window = useSpectrumWindow(nchannels);
  const range = useSpectrumRange(spectrum?.values, window.shown);
  // A model without noise starts at its brightest channel. The middle channel can be empty, e.g.
  // between two lines.
  const isWhole = pixel === null && selection === null;
  const brightest = useFirst(
    noiseless && isWhole && spectrum ? brightestOf(spectrum.values) : undefined,
  );
  const [chosen, setChannel] = useState<number | null>(null);
  // The channel stays valid if the file is written again with fewer channels.
  const within = (now: number | null) =>
    Math.min(now ?? brightest ?? Math.floor(nchannels / 2), nchannels - 1);
  const channel = within(chosen);
  const step = (by: number) =>
    setChannel((now) => Math.min(window.last, Math.max(window.first, within(now) + by)));
  useStepKeys(moment ? null : step);
  const says = channelTexts(spectrum);

  // The map is one channel, or a moment of the selected channels. If none are selected, the moment
  // uses the channels that the crop keeps.
  const [snr, setSnr] = useState(noiseless ? 0 : MOMENTS_SNR);
  const [line, setLine] = useState<string | null>(null);
  const channels = band ?? cropChannels;
  const plane = usePlane(layer, channel);
  const measured = useCubeMoment(layers[0], dataset, moment, {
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
      // The spectrum now shows the selection, not a pixel.
      pick(null);
      onSelection(region);
    },
  });
  useEscape(band && (() => onBand(null)));
  useEscape(picked && (() => pick(null)));

  return (
    <ViewerFrame<View>
      label="Views of the cube"
      {...tabs}
      value={moment?.key ?? 'channel'}
      onChange={setView}
      texts={texts}
    >
      <ViewerTools
        look={look}
        first={tools}
        layers={layers}
        layer={layer}
        onLayer={setLayer}
        end={<SpectrumDisplay range={range} unit={unitText(layer.unit)} />}
      >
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
      </ViewerTools>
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
              <Note>{snr === 0 || isSignalAlone ? 'No signal' : `No signal above ${snr}σ`}</Note>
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
    </ViewerFrame>
  );
}

function brightestOf(values: (number | null)[]): number {
  return values.reduce<number>(
    (peak, value, i) => ((value ?? -Infinity) > (values[peak] ?? -Infinity) ? i : peak),
    0,
  );
}

// The tabs of the views: the channel, the first moments, and the other moments under More.
//
// isData: Whether the data are shown. Errors and masks have no moments.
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

// The tooltip of the note 'quick look' over a map of a moment
function measuredText(isSignalAlone: boolean, noiseless: boolean): string {
  if (isSignalAlone)
    return 'Measured here from the cube. The dataset keeps its signal alone (e.g. by the mask of its light, or without noise): it is of all its voxels';
  return `Measured here from the cube${noiseless ? '' : '; the dataset stays a cube'}`;
}

// The field of the signal-to-noise ratio that a voxel needs to count in the moments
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

// The title of the spectrum: the pixel, the selection or the whole cube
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
