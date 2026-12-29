// A cut drawn over a map, and its ends to drag.
import { handleProps } from '@/shared/ui/hooks/drag';
import type { Line, Pixel } from './cut';
import type { Region } from './useZoom';

// A line over a map, on a halo: seen on its dark parts and on its light
// ones
export function CutLine({ line: [a, b], ny }: { line: Line; ny: number }) {
  const d = `M${a[0] + 0.5} ${ny - a[1] - 0.5}L${b[0] + 0.5} ${ny - b[1] - 0.5}`;
  return (
    <g className="board-cut">
      <path className="board-halo" d={d} />
      <path d={d} />
    </g>
  );
}

// The ends of a cut across a map (its shape, and the part of it shown),
// which a drag moves, each to a pixel of the map; the cut changes as they
// move, and as one is let go (done)
export function CutEnds({
  shape: [ny, nx],
  shown: [x0, x1, y0, y1],
  line,
  onChange,
}: {
  shape: [number, number];
  shown: Region;
  line: Line;
  onChange: (line: Line) => void;
}) {
  const [w, h] = [x1 - x0 + 1, y1 - y0 + 1];
  const pixelAt = (element: Element, clientX: number, clientY: number): Pixel => {
    const box = element.parentElement!.getBoundingClientRect();
    const x = Math.round(x0 + ((clientX - box.left) / box.width) * w - 0.5);
    const y = Math.round(y1 + 0.5 - ((clientY - box.top) / box.height) * h);
    return [Math.min(nx - 1, Math.max(0, x)), Math.min(ny - 1, Math.max(0, y))];
  };
  return line.map(([x, y], k) => {
    const [left, top] = [(x + 0.5 - x0) / w, (y1 + 0.5 - y) / h];
    if (left < 0 || left > 1 || top < 0 || top > 1) return null;
    return (
      <span
        key={k}
        className="board-end"
        data-export="skip"
        role="slider"
        aria-label={`The ${k ? 'second' : 'first'} end of the cut`}
        aria-valuenow={Math.round(x)}
        aria-valuetext={`Pixel ${Math.round(x)}, ${Math.round(y)}`}
        title="Drag this end of the cut"
        style={{ left: `${100 * left}%`, top: `${100 * top}%` }}
        {...handleProps<HTMLSpanElement>((event) => {
          const next: Line = [...line];
          next[k] = pixelAt(event.currentTarget, event.clientX, event.clientY);
          onChange(next);
        })}
      />
    );
  });
}
