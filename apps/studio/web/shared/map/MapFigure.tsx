// A map of a fixed size on the page, with a title. Several such maps can stand side by side and
// share a colour bar. A map of a cut also has numbers along its axes. While the values are loading,
// a waiting sign takes the place of the map, and the marks are drawn over it.
import type { ReactNode } from 'react';
import { Waiting } from '@/shared/ui/state/Waiting';
import { Figure } from '@/shared/ui/view/Figure';
import styles from './MapFigure.module.css';
import { MapView } from './MapView';
import { MapPixelsContext, type Pixel } from './pixels';
import type { Stretching } from './stretch';
import type { useZoom } from './useZoom';

export function MapFigure({
  title,
  about,
  values,
  shape,
  range,
  diverging,
  size: [width, height],
  zoom = null,
  onHover,
  onPick,
  axes,
  label,
  children,
  ...stretching
}: Stretching & {
  title: ReactNode;
  about?: ReactNode;
  // `values` is undefined while the values are loading, and `range` is null while the range of the
  // colours is not known
  values: Float32Array | undefined;
  shape: [ny: number, nx: number];
  range: [number, number] | null;
  diverging?: boolean;
  // The size of the map on the page (px)
  size: [width: number, height: number];
  // The shown part of the map. null shows the whole map and stretches it to the size, e.g. for a
  // cut. If `wheel` is false, the wheel scrolls the page and does not zoom the map.
  zoom?: { of: ReturnType<typeof useZoom>; wheel: boolean } | null;
  onHover: (pixel: Pixel | null) => void;
  onPick?: (pixel: Pixel) => void;
  // The numbers along the axes, under the map and at its left
  axes?: ReactNode;
  label: string;
  // The marks over the map
  children?: ReactNode;
}) {
  const [ny, nx] = shape;
  const shown = zoom?.of.shown ?? [0, nx - 1, 0, ny - 1];
  return (
    <Figure title={title} about={about} isNarrow width={width}>
      <div className={styles.map} style={{ height }}>
        {values && range && values.length === nx * ny ? (
          <MapView
            values={values}
            shape={shape}
            shown={shown}
            range={range}
            diverging={diverging}
            onPick={onPick}
            onHover={onHover}
            onZoom={zoom?.wheel ? zoom.of.zoomAt : undefined}
            onPan={zoom?.of.panBy}
            onWhole={zoom?.of.whole}
            {...stretching}
            label={label}
          >
            {children}
          </MapView>
        ) : (
          <MapPixelsContext value={{ shape, shown, selection: null }}>
            <Waiting />
            {children}
          </MapPixelsContext>
        )}
      </div>
      {axes}
    </Figure>
  );
}
