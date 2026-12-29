// The galaxy as an observation of the project sees it ("Seen by", in the
// viewer of the galaxy; see the server's /views/observed): its model on the
// grid of the observation, through its instrument, at the values of its
// parameters as they are set (as the edits settle, not as saved); its
// field moved to the galaxy, if the galaxy is out of it; in the viewer of
// its kind of data: a cube (its channels, its spectra, and the moments
// measured from it, as from data), or maps (an image, or moment maps,
// measured as the observation measures them).
// What the library notes as it sets them up shows over it, and why the
// observation cannot see the galaxy, if it cannot (e.g. a band of an
// image that none of its components emits in).
import { useDebouncedValue } from '@mantine/hooks';
import { useMemo, useState } from 'react';
import { momentOfItem } from '@/entities/dataset/moments';
import type { Options } from '@/entities/library/schema';
import { usePiece } from '@/entities/piece/queries';
import { useBlockPath } from '@/entities/project/queries';
import { CubeViewer } from '@/features/viewers/CubeViewer';
import { MapsViewer, type MapItem } from '@/features/viewers/MapsViewer';
import { useObserved, type GalaxyRender } from '@/shared/api/queries';
import { fieldOf, frameAbout, frameOf, overlap, pixelOf, type SkyFrame } from '@/shared/lib/sky';
import { type Region } from '@/shared/map/pixels';
import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import { Waiting } from '@/shared/ui/state/Waiting';
import { Picture } from '@/shared/ui/view/Picture';

// (the kinds of observations shown, on a grid of pixels: a cube, an image,
// moment maps)
const SHOWN = ['pixel_spectra', 'pixel_brightness', 'pixel_moments'];

// (as the edits settle, ms)
const SETTLE_MS = 300;

interface SeenViewProps {
  project: string;
  galaxy: Options;
  properties: Record<string, unknown>;
  observation: string;
  // The galaxy itself, rendered: where it is on the sky
  render: GalaxyRender | undefined;
}

export function SeenView({ project, galaxy, properties, observation, render }: SeenViewProps) {
  // (a key of text, so that the same galaxy, settled, is not asked again)
  const [settledKey] = useDebouncedValue(JSON.stringify([galaxy, properties]), SETTLE_MS);
  const [settledGalaxy, settledProperties] = useMemo(
    () => JSON.parse(settledKey) as [Options, Record<string, unknown>],
    [settledKey],
  );
  const seen = usePiece(useBlockPath(project, 'observations', observation));
  const placed = useObserved(project, settledGalaxy, settledProperties, observation, seen.data);
  const shift = useMemo(
    () => (placed.data && render ? shiftInto(placed.data, render) : null),
    [placed.data, render],
  );
  const moved = useObserved(
    project,
    shift ? settledGalaxy : undefined,
    settledProperties,
    observation,
    seen.data,
    undefined,
    null,
    shift,
  );
  const observed = shift ? moved : placed;
  // (a galaxy out of the channels too has no light in the field it is moved
  // to: the library's note says it all)
  const isMoved = shift !== null && observed.data?.placement?.in_channels !== false;
  return (
    <div className="gx-seen">
      {observed.data && (isMoved || observed.data.notes.length > 0) && (
        <ul className="obs-notes" aria-label="Notes of the observation">
          {isMoved && (
            <li>The galaxy is out of the field of {observation}: the field is moved to it</li>
          )}
          {observed.data.notes.map((note, i) => (
            <li key={i}>{note}</li>
          ))}
        </ul>
      )}
      {observed.error && (
        <div className="obs-problem">
          <p>
            <b>{observation}</b> cannot see this galaxy
          </p>
          <Failure>{observed.error.message}</Failure>
        </div>
      )}
      {!observed.error && !observed.data && <Waiting />}
      {!observed.error && observed.data && (
        <Picture label={`The galaxy as ${observation} sees it`} className="gx-seen-picture">
          <Shown key={observation} observed={observed.data} shift={shift} />
        </Picture>
      )}
    </div>
  );
}

type Observed = NonNullable<ReturnType<typeof useObserved>['data']>;

// How far a galaxy moves to the middle of the field of an observation (x,
// y; arcsec), if it is all out of it
function shiftInto(observed: Observed, render: GalaxyRender): [number, number] | null {
  const [array] = observed.arrays;
  const frame = frameOf(array?.step, array?.rpix, observed.rota);
  if (!frame) return null;
  const field = fieldOf(frame, [array.shape[0], array.shape[1]]);
  const shape: [number, number] = [render.size, render.size];
  const galaxy = fieldOf(frameAbout(render.centre, render.step, shape), shape);
  return overlap(field, galaxy)
    ? null
    : [field.centre[0] - galaxy.centre[0], field.centre[1] - galaxy.centre[1]];
}

// The model as observed, in the viewer of its kind; its positions on the
// sky those of the galaxy where it is, if it is moved into the field
function Shown({ observed, shift }: { observed: Observed; shift: [number, number] | null }) {
  const [selection, setSelection] = useState<Region | null>(null);
  const [band, setBand] = useState<[number, number] | null>(null);
  const models = observed.arrays.filter((array) => array.kind === 'model');
  if (!SHOWN.includes(observed.type) || models.length === 0) {
    return <Empty>Not drawn yet: {observed.type.replaceAll('_', ' ')}</Empty>;
  }
  const [model] = models;
  const kept = frameOf(model.step, model.rpix, observed.rota);
  const frame: SkyFrame | null = kept && shift ? { ...kept, rpix: pixelOf(shift, kept) } : kept;
  if (observed.type === 'pixel_spectra') {
    return (
      <CubeViewer
        key={model.path}
        layers={[
          { key: 'data', title: 'Model', path: model.path, hdu: 0, unit: model.unit || null },
        ]}
        shape={model.shape}
        selection={selection}
        band={band !== null && band[1] < model.shape[2] ? band : null}
        onSelection={setSelection}
        onBand={setBand}
        noiseless
        frame={frame}
        lines={observed.lines}
        vsys={observed.placement?.velocity}
      />
    );
  }
  const maps: MapItem[] = models.map((model) => ({
    key: model.item,
    title: itemTitle(model.item),
    colours:
      model.item === 'moment1'
        ? (observed.placement?.velocity ?? 'median')
        : /^(moment[3-9]|h[34])$/.test(model.item)
          ? 'zero'
          : 'sequential',
    layers: [{ key: 'data', title: 'Model', path: model.path, hdu: 0, unit: model.unit || null }],
  }));
  const [nx, ny] = model.shape;
  return (
    <MapsViewer
      key={maps.map((map) => map.layers[0].path).join()}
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
