// What is dragged over a map: the corners of a crop and the ends of a cut, each
// by whole pixels, on the map.
import type { PointerEvent } from 'react';
import { handleProps } from '@/shared/ui/hooks/drag';
import type { Line } from './cut';
import styles from './Handles.module.css';
import { BoxMark, Marks, OutOf } from './Marks';
import { sizeOf, useMapPixels, type Pixel, type Region } from './pixels';

type Drag = PointerEvent<HTMLSpanElement>;

// Where places of the map, between its pixels, are over it, in fractions from
// its top left, and the other way for the pointer
function usePlaces() {
  const { shown } = useMapPixels();
  const [x0, , , y1] = shown;
  const [across, up] = sizeOf(shown);
  return {
    // (null: out of what is shown)
    styleAt: (x: number, y: number) => {
      const [left, top] = [(x - x0) / across, (y1 + 1 - y) / up];
      if (Math.min(left, top) < 0 || Math.max(left, top) > 1) return null;
      return { left: `${100 * left}%`, top: `${100 * top}%` };
    },
    placeOf: ({ currentTarget, clientX, clientY }: Drag): [x: number, y: number] => {
      const box = currentTarget.parentElement!.getBoundingClientRect();
      return [
        x0 + ((clientX - box.left) / box.width) * across,
        y1 + 1 - ((clientY - box.top) / box.height) * up,
      ];
    },
  };
}

const within = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

// The outline of a crop, out of which the map is dimmed, unless a box is
// selected; with onChange, its corners change it, none beyond that across
export function Crop({ box, onChange }: { box: Region; onChange?: (box: Region) => void }) {
  const { selection } = useMapPixels();
  return (
    <>
      <Marks>
        {selection === null && <OutOf box={box} />}
        <BoxMark box={box} />
      </Marks>
      {onChange && <Corners box={box} onChange={onChange} />}
    </>
  );
}

function Corners({ box, onChange }: { box: Region; onChange: (box: Region) => void }) {
  const {
    shape: [ny, nx],
  } = useMapPixels();
  const { styleAt, placeOf } = usePlaces();
  const [x0, x1, y0, y1] = box;
  const moveTo = (isLeft: boolean, isBottom: boolean, event: Drag) => {
    // (the edge between two pixels nearest to the pointer)
    const [x, y] = placeOf(event).map(Math.round);
    onChange([
      isLeft ? within(x, 0, x1) : x0,
      isLeft ? x1 : within(x - 1, x0, nx - 1),
      isBottom ? within(y, 0, y1) : y0,
      isBottom ? y1 : within(y - 1, y0, ny - 1),
    ]);
  };
  return [true, false].flatMap((isLeft) =>
    [true, false].map((isBottom) => {
      const style = styleAt(isLeft ? x0 : x1 + 1, isBottom ? y0 : y1 + 1);
      return (
        style && (
          <span
            key={`${isLeft}${isBottom}`}
            className={`${styles.handle} ${styles.corner}`}
            data-rising={isLeft === isBottom || undefined}
            style={style}
            {...handleProps<HTMLSpanElement>((event) => moveTo(isLeft, isBottom, event))}
          />
        )
      );
    }),
  );
}

// The ends of a cut
export function CutEnds({ line, onChange }: { line: Line; onChange: (line: Line) => void }) {
  const {
    shape: [ny, nx],
  } = useMapPixels();
  const { styleAt, placeOf } = usePlaces();
  const pixelUnder = (event: Drag): Pixel => {
    const [x, y] = placeOf(event);
    return [within(Math.round(x - 0.5), 0, nx - 1), within(Math.round(y - 0.5), 0, ny - 1)];
  };
  return line.map(([x, y], k) => {
    const style = styleAt(x + 0.5, y + 0.5);
    return (
      style && (
        <span
          key={k}
          className={`${styles.handle} ${styles.end}`}
          data-export="skip"
          role="slider"
          aria-label={`The ${k ? 'second' : 'first'} end of the cut`}
          aria-valuenow={Math.round(x)}
          aria-valuetext={`Pixel ${Math.round(x)}, ${Math.round(y)}`}
          title="Drag this end of the cut"
          style={style}
          {...handleProps<HTMLSpanElement>((event) => {
            const next: Line = [...line];
            next[k] = pixelUnder(event);
            onChange(next);
          })}
        />
      )
    );
  });
}
