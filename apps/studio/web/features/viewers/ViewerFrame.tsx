import { useState, type ReactNode } from 'react';
import { MapField, SelectTools } from '@/shared/map/MapTools';
import type { MapLook } from '@/shared/map/useMapLook';
import { Segments } from '@/shared/ui/field/Segments';
import { ToolBar } from '@/shared/ui/view/ToolBar';
import { type PictureText, type ViewItem, ViewTabs } from '@/shared/ui/view/ViewTabs';
import type { Layer } from './layers';

// The tabs of a viewer, and the picture under them. The tabs of the views come first, then the tabs
// of the texts. A chosen text takes the place of the picture.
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
  // The key of the chosen text; null if a view is chosen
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

// The tools of a viewer of maps, in this order: the tools in `first`, the menu of the layers if
// there are several, the tools of the viewer, and the tools that every map has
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
