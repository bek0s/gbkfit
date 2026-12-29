// A map of a size on the page, its name over it, its marks on it and, of a
// cut, the numbers of its axes about it: one of several beside each other,
// which share a colour bar. Without its values yet it is a wait.
import type { ReactNode } from 'react';
import { Waiting } from '@/shared/ui/state/Waiting';
import { FigureTitle } from '@/shared/ui/view/FigureTitle';
import type { Pixel } from './cut';
import { MapView } from './MapView';
import { Compass, SkyMarks, type Sky } from './SkyMarks';
import type { Stretching } from './stretch';
import type { useZoom } from './useZoom';

// The contours of a model over a map: a path in its pixels, of the model
// over the errors of the data, in its colour
export interface Contour {
  key: string;
  d: string;
  colour: string;
}

export function MapFigure({
  title,
  about,
  values,
  shape: [ny, nx],
  range,
  diverging = false,
  size: [width, height],
  zoom = null,
  sky = null,
  contours = [],
  mark = null,
  cursor,
  onCursor,
  onPick,
  axes,
  label,
  lines,
  children,
  ...stretching
}: Stretching & {
  title: ReactNode;
  about?: ReactNode;
  // Its values (ny by nx; none yet: a wait), over a range of colours
  // (null: not known yet)
  values: Float32Array | undefined;
  shape: [number, number];
  range: [number, number] | null;
  diverging?: boolean;
  // (of the map on the page, px)
  size: [number, number];
  // The part of the sky shown (null: all of it, stretched to its size, e.g.
  // of a cut); wheel: whether the wheel zooms it (else it rolls the page)
  zoom?: { of: ReturnType<typeof useZoom>; wheel: boolean } | null;
  // Its marks: north and east, the beam and a scale (of the first map of a
  // view)
  sky?: Sky | null;
  contours?: Contour[];
  // The pixel picked, and that under the pointer on any map of the view
  mark?: Pixel | null;
  cursor: Pixel | null;
  onCursor: (pixel: Pixel | null) => void;
  onPick?: (pixel: Pixel) => void;
  // The numbers about it: under it, and hung at its left
  axes?: ReactNode;
  label: string;
  // What goes over it in its pixels, and in its box
  lines?: ReactNode;
  children?: ReactNode;
}) {
  const shown = zoom?.of.shown ?? [0, nx - 1, 0, ny - 1];
  const [x0, x1, y0, y1] = shown;
  return (
    <figure className="board-figure" style={{ width }}>
      <FigureTitle title={title} about={about} />
      <div className="board-map" style={{ height }}>
        {values && range && values.length === nx * ny ? (
          <MapView
            values={values}
            shape={[ny, nx]}
            range={range}
            diverging={diverging}
            window={shown}
            onPick={onPick && ((x, y) => onPick([x, y]))}
            onHover={onCursor}
            onZoom={zoom?.wheel ? zoom.of.zoomAt : undefined}
            onPan={zoom?.of.panBy}
            onWhole={zoom?.of.whole}
            {...stretching}
            label={label}
          />
        ) : (
          <Waiting />
        )}
        <svg
          className="board-over"
          viewBox={`${x0} ${ny - 1 - y1} ${x1 - x0 + 1} ${y1 - y0 + 1}`}
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          {contours.map(({ key, d, colour }) => (
            <g key={key} style={{ stroke: colour }}>
              <path className="board-halo" d={d} />
              <path d={d} />
            </g>
          ))}
          {lines}
          {mark && (
            <rect className="board-mark" x={mark[0]} y={ny - 1 - mark[1]} width={1} height={1} />
          )}
          {cursor && cursor[0] < nx && cursor[1] < ny && (
            <g className="board-cross" data-export="skip">
              <path
                d={`M${x0} ${ny - cursor[1] - 0.5}H${x1 + 1}M${cursor[0] + 0.5} ${ny - 1 - y1}V${ny - y0}`}
              />
              <rect x={cursor[0]} y={ny - 1 - cursor[1]} width={1} height={1} />
            </g>
          )}
        </svg>
        {sky && <SkyMarks frame={sky.frame} across={x1 - x0 + 1} beam={sky.beam} />}
        {sky && <Compass rota={sky.frame.rota} />}
        {children}
      </div>
      {axes}
    </figure>
  );
}
