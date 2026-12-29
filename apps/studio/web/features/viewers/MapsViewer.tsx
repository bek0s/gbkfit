// Maps on one grid (e.g. moment maps), to look at: one at a time, a tab
// each (the first few, the others under More), and its texts (e.g. the
// headers of their files) after them; its data, or the map of their errors
// or of their mask (its layers, chosen among the tools); in a map panel
// (see MapPanel: as every map of the Studio). A crop (an edit) is
// outlined, by the numbers of the pixels where it can be set, and the
// pixels the edits leave out are blank on the data.
import { useMemo, useState, type ReactNode } from 'react';
import { beamAt } from '@/entities/dataset/arrays';
import type { ArrayInfo } from '@/shared/api/contract';
import type { DatasetOf } from '@/shared/api/queries';
import type { SkyFrame } from '@/shared/lib/sky';
import { unitText } from '@/shared/lib/units';
import { MapPanel } from '@/shared/map/MapPanel';
import { MapField, SelectTools } from '@/shared/map/MapTools';
import { type Region } from '@/shared/map/pixels';
import { robustRange, type Colours } from '@/shared/map/range';
import { useMapLook } from '@/shared/map/useMapLook';
import { Segments } from '@/shared/ui/field/Segments';
import { Failure } from '@/shared/ui/state/Note';
import { PictureBody } from '@/shared/ui/view/Picture';
import { ToolBar } from '@/shared/ui/view/ToolBar';
import { type PictureText, ViewTabs } from '@/shared/ui/view/ViewTabs';
import type { Layer } from './layers';
import { useMapLayer } from './reads';

// The most maps with a tab of their own
const TABS = 4;

// A map: its key, its title, how its colours run (sequential, diverging
// about its median, or about 0), and its layers (its data first)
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
  // The shape of the maps (x, y)
  shape: [number, number];
  selection: Region | null;
  onSelection: (selection: Region | null) => void;
  crop?: Region | null;
  // How a drag of its corners changes it (none: the maps are not cropped)
  onCrop?: (crop: Region) => void;
  // The pixels the edits leave out (1; null: none), of every map
  out?: Uint8Array | null;
  // The key of the map shown first (none: the first)
  start?: string;
  // Its texts, and what the tools begin with (e.g. a toggle)
  texts?: PictureText[];
  tools?: ReactNode;
  // The pixels of the maps on the sky (none: not known)
  frame?: SkyFrame | null;
  // The beam of their data, drawn on them
  beam?: ArrayInfo['beam'];
  // The dataset they are of, whose data show as a fit has them: blank where
  // it leaves them out (none: as they are in their files)
  dataset?: DatasetOf | null;
}) {
  const [nx, ny] = shape;
  const [mapKey, setMapKey] = useState(start ?? maps[0]?.key);
  const [layerKey, setLayerKey] = useState<Layer['key']>('data');
  // The text shown, by its key; null: a map
  const [text, setText] = useState<string | null>(null);
  // The first, if the one chosen is gone, and its data, if it has not the layer
  const map = maps.find((m) => m.key === mapKey) ?? maps[0];
  const layer = map.layers.find((l) => l.key === layerKey) ?? map.layers[0];
  const isData = layer.key === 'data';
  const { values, unit, isFitted, error } = useMapLayer(map.key, layer, dataset);
  // How many of its pixels are fitted, told if not all are
  const counted =
    values && isFitted
      ? values.reduce((n, value, i) => n + (Number.isFinite(value) && !out?.[i] ? 1 : 0), 0)
      : undefined;
  const colours = isData ? map.colours : 'sequential';
  // The mask, 0 to 1
  const range: [number, number] =
    values && layer.key !== 'mask' ? robustRange(values, colours) : [0, 1];
  const look = useMapLook([ny, nx], frame, { selection, onSelection });
  const shownText = texts?.find(({ key }) => key === text);
  const [items, more] = useMemo(() => {
    const tabs = maps.map((m) => ({ value: m.key, label: m.title }));
    return tabs.length > TABS ? [tabs.slice(0, TABS - 1), tabs.slice(TABS - 1)] : [tabs, []];
  }, [maps]);
  return (
    <>
      <ViewTabs
        label="Maps"
        items={items}
        more={more}
        value={map.key}
        onChange={(key) => {
          setText(null);
          setMapKey(key);
        }}
        texts={texts}
        text={shownText?.key ?? null}
        onText={setText}
      />
      {shownText ? (
        shownText.content
      ) : (
        <>
          <ToolBar end={<MapField look={look} />}>
            {tools}
            {map.layers.length > 1 && (
              <Segments
                options={map.layers.map((l) => ({ value: l.key, label: l.title }))}
                value={layer.key}
                onChange={setLayerKey}
                label="The layer of the map shown"
              />
            )}
            <SelectTools look={look} />
          </ToolBar>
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
        </>
      )}
    </>
  );
}
