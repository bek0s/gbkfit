// The viewer of several maps on one grid, e.g. moment maps. It shows one map at a time: the first
// maps have tabs, and the others are under More. Other tabs show texts, e.g. the headers of the
// files. A menu chooses the data, the errors or the mask of the map.
//
// A crop is an edit of the dataset: it has an outline, and where the user can change it, the
// numbers of its edge pixels. Pixels that the edits leave out are blank on the data.
import { useMemo, useState, type ReactNode } from 'react';
import { beamAt, type ArrayBeam } from '@/entities/dataset/arrays';
import type { DatasetSource } from '@/shared/api/contract';
import type { SkyFrame } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import { MapPanel } from '@/shared/map/MapPanel';
import { type Region } from '@/shared/map/pixels';
import { robustRange, type Colours } from '@/shared/map/range';
import { useMapLook } from '@/shared/map/useMapLook';
import { Failure } from '@/shared/ui/state/Note';
import { PictureBody } from '@/shared/ui/view/Picture';
import type { PictureText } from '@/shared/ui/view/ViewTabs';
import { type Layer, useLayer } from './layers';
import { useMapLayer } from './reads';
import { ViewerFrame, ViewerTools } from './ViewerFrame';

// If there are more maps than this, the last ones are under More
const TABS = 4;

// A map of the viewer.
//
// colours: How the colours run: sequential, or diverging about the median or about 0.
// layers: The data first, then the errors and the mask, if there are any.
export interface MapItem {
  key: string;
  title: string;
  colours: Colours;
  layers: Layer[];
}

export function MapsViewer({
  maps,
  shape,
  selection,
  onSelection,
  crop = null,
  onCrop,
  out = null,
  start,
  texts,
  tools,
  frame = null,
  beam = null,
  dataset = null,
}: {
  maps: MapItem[];
  // The numbers of pixels along x and y
  shape: [number, number];
  selection: Region | null;
  onSelection: (selection: Region | null) => void;
  crop?: Region | null;
  // Take the crop that the user drags. Without this function the crop cannot be dragged.
  onCrop?: (crop: Region) => void;
  // The pixels of every map that the edits leave out, marked by 1; null if there are none
  out?: Uint8Array | null;
  // The key of the map that is shown first; by default the first map
  start?: string;
  // Tabs with texts, and the first tools of the bar, e.g. a toggle
  texts?: PictureText[];
  tools?: ReactNode;
  // The position of the pixels on the sky; null if it is not known
  frame?: SkyFrame | null;
  // The beam of the data, drawn on the maps
  beam?: ArrayBeam | null;
  // The dataset that the maps belong to. The data are then shown as a fit has them, blank where it
  // ignores them. Without a dataset, the maps are shown as they are in their files.
  dataset?: DatasetSource | null;
}) {
  const [nx, ny] = shape;
  const [mapKey, setMapKey] = useState(start ?? maps[0]?.key);
  // If the chosen map is gone, the first one is shown.
  const map = maps.find((m) => m.key === mapKey) ?? maps[0];
  const [layer, setLayer] = useLayer(map.layers);
  const isData = layer.key === 'data';
  const { values, unit, isFitted, error } = useMapLayer(map.key, layer, dataset);
  // The number of fitted pixels, which is shown if some pixels are not fitted
  const counted =
    values && isFitted
      ? values.reduce((n, value, i) => n + (Number.isFinite(value) && !out?.[i] ? 1 : 0), 0)
      : undefined;
  const colours = isData ? map.colours : 'sequential';
  // A mask has values from 0 to 1.
  const range: [number, number] =
    values && layer.key !== 'mask' ? robustRange(values, colours) : [0, 1];
  const look = useMapLook([ny, nx], frame, { selection, onSelection });
  const [items, more] = useMemo(() => {
    const tabs = maps.map((m) => ({ value: m.key, label: m.title }));
    return tabs.length > TABS ? [tabs.slice(0, TABS - 1), tabs.slice(TABS - 1)] : [tabs, []];
  }, [maps]);
  return (
    <ViewerFrame
      label="Maps"
      items={items}
      more={more}
      value={map.key}
      onChange={setMapKey}
      texts={texts}
    >
      <ViewerTools look={look} first={tools} layers={map.layers} layer={layer} onLayer={setLayer} />
      <PictureBody>
        <MapPanel
          look={look}
          title={isData ? map.title : `${map.title}, ${layer.title.toLowerCase()}`}
          about={
            counted !== undefined && values && counted < values.length
              ? `${counted} of ${values.length} pixels are fitted`
              : undefined
          }
          map={values ? { values, unit: unitText(unit) } : null}
          colours={{
            range,
            diverging: colours !== 'sequential',
            stretchKey: `${map.key}/${layer.key}`,
          }}
          mask={isData ? { out } : undefined}
          beam={beamAt(beam, null)}
          crop={crop}
          onCrop={onCrop}
          label={`The ${layer.title.toLowerCase()} of ${map.title}`}
          fallback={error && <Failure>{error.message}</Failure>}
        />
      </PictureBody>
    </ViewerFrame>
  );
}
