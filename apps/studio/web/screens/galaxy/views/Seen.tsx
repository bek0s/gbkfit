// The galaxy as an observation of the project sees it ("Seen by", in the
// viewer of the galaxy; see the server's GalaxyThrough): its model on the
// grid of the observation, through its instrument, at the values of its
// parameters as they are set (as the edits settle, not as saved); its
// field moved to the galaxy, if the galaxy is out of it; in the viewer of
// its kind of data: a cube (its channels, its spectra, and the moments
// measured from it, as from data), or maps (an image, or moment maps,
// measured as the observation measures them).
// What the library notes as it sets them up shows over it. While the galaxy
// changes, the viewer stays as it is looked at (its channel, its tab, what is
// picked), and so does its last picture, dimmed, while the observation cannot
// see the galaxy (e.g. a band of an image that none of its components emits
// in): then why shows over it, or, without a picture, in its place.
import { useDebouncedValue } from '@mantine/hooks';
import { useMemo, useState } from 'react';
import { momentOfItem } from '@/entities/dataset/moments';
import { channelsOf, pixelsOf } from '@/entities/evaluation/items';
import { useEvaluation, type Evaluated } from '@/entities/evaluation/queries';
import type { GalaxyToDraw } from '@/entities/galaxy/queries';
import { CubeViewer } from '@/features/viewers/CubeViewer';
import type { Layer } from '@/features/viewers/layers';
import { MapsViewer, type MapItem } from '@/features/viewers/MapsViewer';
import type { EvaluatedItem } from '@/shared/api/contract';
import { pixelOf, skyFrameOf } from '@/shared/lib/sky';
import { useLastAnswer } from '@/shared/lib/useLast';
import { type Region } from '@/shared/map/pixels';
import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import { Waiting } from '@/shared/ui/state/Waiting';
import { Picture } from '@/shared/ui/view/Picture';
import styles from './Seen.module.css';
import { ViewError } from './ViewError';

// (the kinds of observations shown, on a grid of pixels: a cube, an image,
// moment maps)
const SHOWN = ['pixel_spectra', 'pixel_brightness', 'pixel_moments'];

// (as the edits settle, ms)
const SETTLE_MS = 300;

interface SeenViewProps {
  galaxy: GalaxyToDraw;
  observation: string;
}

export function SeenView({ galaxy, observation }: SeenViewProps) {
  // (a key of text, so that the same galaxy, settled, is not asked again)
  const [settledKey] = useDebouncedValue(JSON.stringify(galaxy), SETTLE_MS);
  const settled = useMemo(() => JSON.parse(settledKey) as GalaxyToDraw, [settledKey]);
  const { data: model, error } = useLastAnswer(
    useEvaluation({
      kind: 'galaxy-through',
      ...settled,
      observation,
      dataset: null,
      shift: 'into-field',
      with_mock: false,
    }),
  );
  const problems = model?.problems ?? [];
  // (a galaxy out of the channels too has no light in the field it is moved
  // to: the library's note says it all)
  const isMoved =
    model !== undefined && isShifted(model) && model.placement?.is_in_channels !== false;
  return (
    <div className={styles.seen} data-fills>
      {(isMoved || problems.length > 0) && (
        <ul className={styles.notes} aria-label="Notes of the observation">
          {isMoved && (
            <li>The galaxy is out of the field of {observation}: the field is moved to it</li>
          )}
          {problems.map(({ message }, i) => (
            <li key={i}>{message}</li>
          ))}
        </ul>
      )}
      {model ? (
        <Picture
          label={`The galaxy as ${observation} sees it`}
          className={styles.picture}
          stale={error !== null}
        >
          {/* (what is picked of it is of its pixels and its channels) */}
          <Shown key={model.items[0]?.shape.join()} model={model} />
        </Picture>
      ) : error ? (
        <div className={styles.problem}>
          <p>
            <b>{observation}</b> cannot see this galaxy
          </p>
          <Failure>{error.message}</Failure>
        </div>
      ) : (
        <Waiting />
      )}
      {model && error && (
        <ViewError message={`${observation} cannot see this galaxy: ${error.message}`} over />
      )}
    </div>
  );
}

const isShifted = ({ shift: [x, y] }: Evaluated) => x !== 0 || y !== 0;

// The model as observed, in the viewer of its kind; its positions on the
// sky those of the galaxy where it is, if it is moved into the field
function Shown({ model }: { model: Evaluated }) {
  const [selection, setSelection] = useState<Region | null>(null);
  const [band, setBand] = useState<[number, number] | null>(null);
  const { observation_type: type, items, placement } = model;
  if (!SHOWN.includes(type) || items.length === 0) {
    return <Empty>Not drawn yet: {type.replaceAll('_', ' ')}</Empty>;
  }
  const [first] = items;
  const layerOf = ({ name, unit }: EvaluatedItem): Layer => ({
    key: 'data',
    title: 'Model',
    unit,
    viewed: model,
    item: name,
    kind: 'model',
  });
  const kept = skyFrameOf(model.sky);
  const frame = kept && isShifted(model) ? { ...kept, rpix: pixelOf(model.shift, kept) } : kept;
  const [nx, ny] = pixelsOf(first);
  if (type === 'pixel_spectra') {
    return (
      <CubeViewer
        layers={[layerOf(first)]}
        shape={[nx, ny, channelsOf(first)]}
        selection={selection}
        band={band}
        onSelection={setSelection}
        onBand={setBand}
        noiseless
        frame={frame}
        lines={model.lines}
        vsys={placement?.systemic_velocity}
      />
    );
  }
  const maps: MapItem[] = items.map((item) => ({
    key: item.name,
    title: itemTitle(item.name),
    colours:
      item.name === 'moment1'
        ? (placement?.systemic_velocity ?? 'median')
        : /^(moment[3-9]|h[34])$/.test(item.name)
          ? 'zero'
          : 'sequential',
    layers: [layerOf(item)],
  }));
  return (
    <MapsViewer
      maps={maps}
      shape={[nx, ny]}
      selection={selection}
      onSelection={setSelection}
      frame={frame}
    />
  );
}

// (what an item of an observation is, to people)
function itemTitle(item: string): string {
  if (item === 'brightness') return 'Brightness';
  const moment = momentOfItem(item);
  return moment?.title ?? (/^moment\d$/.test(item) ? `Moment ${item.slice(6)}` : item);
}
