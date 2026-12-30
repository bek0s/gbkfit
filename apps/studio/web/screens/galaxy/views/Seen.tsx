// The galaxy as an observation of the project records it (see the server's GalaxyThrough): the
// model on the grid of the observation, through its instrument, at the current values of the
// parameters. The viewer fits the kind of data: channels, spectra and moments of a cube, or maps.
// The notes of the library are written above the viewer.
//
// If the galaxy is outside the field, the field is moved to it. If the observation cannot see the
// galaxy, e.g. because no component emits in the band of an image, the last picture stays, dimmed,
// and the reason is written over it. The viewer keeps its channel, its tab and its selection while
// the galaxy changes.
import { useState } from 'react';
import { coloursOfItem, titleOfItem } from '@/entities/dataset/moments';
import { channelsOf, pixelsOf } from '@/entities/evaluation/items';
import { useEvaluation, type Evaluated } from '@/entities/evaluation/queries';
import type { GalaxyToDraw } from '@/entities/galaxy/queries';
import { drawnKindOf } from '@/entities/observation/kinds';
import { errorText } from '@/entities/parameter/errorText';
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
import { useGalaxyViews } from './context';
import styles from './Seen.module.css';
import { ViewError } from './ViewError';

interface SeenViewProps {
  galaxy: GalaxyToDraw;
  observation: string;
}

export function SeenView({ galaxy, observation }: SeenViewProps) {
  const {
    data: model,
    error,
    isStale,
  } = useLastAnswer(
    useEvaluation({
      kind: 'galaxy-through',
      ...galaxy,
      observation,
      dataset: null,
      shift: 'into-field',
      with_mock: false,
    }),
  );
  const { params } = useGalaxyViews();
  const why = error && errorText(error, params);
  const problems = model?.problems ?? [];
  // If the galaxy is also outside the channels, it has no light in the moved field. The library has
  // a note for this case, so the note about the field is left out.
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
          stale={isStale}
        >
          {/* A new shape starts a new viewer, because a selection belongs to the pixels and
              channels of its shape */}
          <Shown key={model.items[0]?.shape.join()} model={model} />
        </Picture>
      ) : why ? (
        <Empty title={`${observation} cannot see this galaxy`}>
          <Failure>{why}</Failure>
        </Empty>
      ) : (
        <Waiting />
      )}
      {model && why && <ViewError message={`${observation} cannot see this galaxy: ${why}`} />}
    </div>
  );
}

const isShifted = ({ shift: [x, y] }: Evaluated) => x !== 0 || y !== 0;

// The model in the viewer for its kind of data. If the field was moved to the galaxy, the
// coordinates are still those of the galaxy on the sky.
function Shown({ model }: { model: Evaluated }) {
  const [selection, setSelection] = useState<Region | null>(null);
  const [band, setBand] = useState<[number, number] | null>(null);
  const { observation_type: type, items, placement } = model;
  const drawnKind = drawnKindOf(type);
  if (drawnKind?.at !== 'pixels' || items.length === 0) {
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
  if (drawnKind.measures === 'spectra') {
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
    title: titleOfItem(item.name, 'Brightness'),
    colours: coloursOfItem(item.name, placement?.systemic_velocity),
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
