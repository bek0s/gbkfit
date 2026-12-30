// The handles that can be dragged on a map: the corners of a crop and the ends of a cut. A handle
// moves by whole pixels and stays on the map.
import type { PointerEvent } from 'react';
import { within } from '@/shared/lib/numbers';
import { handleProps } from '@/shared/ui/hooks/drag';
import { isShortcut } from '@/shared/ui/hooks/keys';
import type { CutLine } from './cut';
import styles from './Handles.module.css';
import { BoxMark, Marks, OutOf } from './Marks';
import { sizeOf, useMapPixels, type Pixel, type Region } from './pixels';

type Drag = PointerEvent<HTMLSpanElement>;

// Converts places on the map to places on the page and back. A place on the map is in pixels and
// can lie between two pixels. A place on the page is a fraction of the shown part from its top
// left.
function usePlaces() {
  const { shown } = useMapPixels();
  const [x0, , , y1] = shown;
  const [across, up] = sizeOf(shown);
  return {
    // null if the place is outside the shown part of the map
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

// The outline of a crop. The map outside the crop is dimmed, unless a box is selected, which dims
// the map by itself. With `onChange` the corners can be dragged, but not past the opposite corner.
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
    // The border between two pixels that is nearest to the pointer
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

// How far an arrow key moves an end of a cut, in pixels along x and y
const ARROWS: Record<string, [number, number]> = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowDown: [0, -1],
  ArrowUp: [0, 1],
};

// The two ends of a cut. The end that was pressed last can also be moved with the arrow keys.
export function CutEnds({ line, onChange }: { line: CutLine; onChange: (line: CutLine) => void }) {
  const {
    shape: [ny, nx],
  } = useMapPixels();
  const { styleAt, placeOf } = usePlaces();
  const pixelAt = (x: number, y: number): Pixel => [
    within(Math.round(x), 0, nx - 1),
    within(Math.round(y), 0, ny - 1),
  ];
  return line.map(([x, y], k) => {
    const style = styleAt(x + 0.5, y + 0.5);
    const move = (end: Pixel) => {
      const next: CutLine = [...line];
      next[k] = end;
      onChange(next);
    };
    return (
      style && (
        <span
          key={k}
          className={`${styles.handle} ${styles.end}`}
          data-export="skip"
          role="slider"
          aria-label={`The ${k ? 'second' : 'first'} end of the cut`}
          aria-valuemin={0}
          aria-valuemax={nx - 1}
          aria-valuenow={Math.round(x)}
          aria-valuetext={`Pixel ${Math.round(x)}, ${Math.round(y)}`}
          title="Drag this end of the cut"
          tabIndex={0}
          style={style}
          onKeyDown={(event) => {
            const by = ARROWS[event.key];
            if (by === undefined || isShortcut(event)) return;
            event.preventDefault();
            move(pixelAt(x + by[0], y + by[1]));
          }}
          {...handleProps<HTMLSpanElement>(
            (event) => {
              const [across, up] = placeOf(event);
              move(pixelAt(across - 0.5, up - 0.5));
            },
            (event) => event.currentTarget.focus(),
          )}
        />
      )
    );
  });
}
