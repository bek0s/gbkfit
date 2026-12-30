import { useState, type ReactNode } from 'react';
import { MapField, SelectTools } from '@/shared/map/MapTools';
import type { MapLook } from '@/shared/map/useMapLook';
import { Segments } from '@/shared/ui/field/Segments';
import { ToolBar } from '@/shared/ui/view/ToolBar';
import { type PictureText, type ViewItem, ViewTabs } from '@/shared/ui/view/ViewTabs';
import type { Layer } from './layers';

// The tabs of a viewer over its picture: its views, then its texts, one of which shows in
// place of the picture
export function ViewerFrame<T extends string>({
  label,
  items,
  more,
  value,
  onChange,
  texts,
  children,
}: {
  label: string;
  items: ViewItem<T>[];
  more: ViewItem<T>[];
  value: T;
  onChange: (value: T) => void;
  texts?: PictureText[];
  children: ReactNode;
}) {
  // By its key; null: a view
  const [chosen, setChosen] = useState<string | null>(null);
  const text = texts?.find(({ key }) => key === chosen);
  return (
    <>
      <ViewTabs
        label={label}
        items={items}
        more={more}
        value={value}
        onChange={(next) => {
          setChosen(null);
          onChange(next);
        }}
        texts={texts}
        text={text?.key ?? null}
        onText={setChosen}
      />
      {text ? text.content : children}
    </>
  );
}

// The tools of a viewer of maps: those that it is given first, the choice of the layer, if
// there are several, its own, and those of every map
export function ViewerTools({
  look,
  first,
  layers,
  layer,
  onLayer,
  end,
  children,
}: {
  look: MapLook;
  first: ReactNode;
  layers: Layer[];
  layer: Layer;
  onLayer: (key: Layer['key']) => void;
  end?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <ToolBar
      end={
        <>
          <MapField look={look} />
          {end}
        </>
      }
    >
      {first}
      {layers.length > 1 && (
        <Segments
          options={layers.map(({ key, title }) => ({ value: key, label: title }))}
          value={layer.key}
          onChange={onLayer}
          label="The layer shown"
        />
      )}
      {children}
      <SelectTools look={look} />
    </ToolBar>
  );
}
