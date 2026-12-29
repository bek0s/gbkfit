// A map of a size on the page, its title over it and, of a cut, the numbers of
// its axes about it: one of several beside each other, which share a colour bar.
// Without its values yet it is a wait, under its marks.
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
  // Undefined: not read yet. The range of its colours is null until it is known
  values: Float32Array | undefined;
  shape: [ny: number, nx: number];
  range: [number, number] | null;
  diverging?: boolean;
  // That of the map on the page, in px
  size: [width: number, height: number];
  // The part of the sky shown (null: all of it, stretched to its size, e.g. of a
  // cut), and whether the wheel zooms it, else it rolls the page
  zoom?: { of: ReturnType<typeof useZoom>; wheel: boolean } | null;
  onHover: (pixel: Pixel | null) => void;
  onPick?: (pixel: Pixel) => void;
  // The numbers under it and hung at its left
  axes?: ReactNode;
  label: string;
  // Its marks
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
