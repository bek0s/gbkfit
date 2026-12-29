// A spectrum: its values against the coordinates of its channels along its
// spectral axis, or their numbers, as steps, each channel a bin. It is as wide
// and as tall as its place, the plot itself from edge to edge, so that it lines
// up with the map over it, and its numbers hang about it. It shows some of its
// channels, takes the gestures that it is given (see useSpectrumGestures), and
// has marks, which know where its channels are (see ChannelMarks).
import { useElementSize } from '@mantine/hooks';
import { useId, useRef, type ReactNode } from 'react';
import { readable } from '@/shared/lib/format';
import { extentOf, nearestIndex } from '@/shared/lib/series';
import { PointMenu } from '@/shared/ui/overlay/Menu';
import { BottomAxis, ValueAxis } from './Axes';
import { BandMark } from './ChannelMarks';
import { ChannelPlacesContext, type Band, type ChannelPlaces } from './channels';
import { FOOT } from './frame';
import { pathThrough, stepPath } from './path';
import styles from './SpectrumPlot.module.css';
import { ticks } from './ticks';
import { useSpectrumGestures, type SpectrumGestures } from './useSpectrumGestures';

// The room left over the top of the range and under its bottom, a fraction of
// the plot, so that a peak does not touch its edge, as on the cuts of a map
const HEADROOM = 0.1;
const FOOTROOM = 0.04;

// The least room of a number, across and up (px), and the most of them up
const ACROSS = 60;
const UP = 36;
const MOST_UP = 6;

export function SpectrumPlot({
  values,
  spectral,
  unit,
  shown,
  limits = null,
  hasZero = true,
  curve,
  band = null,
  marks,
  children,
  ...gestures
}: SpectrumGestures & {
  values: (number | null)[];
  // The coordinates of the channels, and their unit (null: not known)
  spectral: number[] | null;
  unit: string | null;
  // The channels shown (null: all of them)
  shown?: Band | null;
  // The range of the values (null: that of those shown, see valueRange)
  limits?: [low: number, high: number] | null;
  // Whether 0 is nothing, not e.g. the peak on a logarithmic scale
  hasZero?: boolean;
  // Another over it, in coordinates of the axis, e.g. the LSF of its instrument
  curve?: [x: number, y: number][];
  // The band selected
  band?: Band | null;
  // What is drawn over its line, and over the plot, in its box
  marks?: ReactNode;
  children?: ReactNode;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const { ref: place, width, height: whole } = useElementSize();
  const height = Math.max(0, whole - FOOT);
  const clip = useId();
  const xs = spectral ?? values.map((_, i) => i);
  const [first, last] = shown ?? [0, values.length - 1];
  const shownXs = xs.slice(first, last + 1);
  // The axis runs from the outer edges of the channels shown
  const step = xs.length > 1 ? (xs[xs.length - 1] - xs[0]) / (xs.length - 1) : 1;
  const half = Math.abs(step) / 2;
  const [x0, x1] = [Math.min(...shownXs) - half, Math.max(...shownXs) + half];
  const [y0, y1] = limits !== null && limits[1] > limits[0] ? limits : valueRange(values, shown);
  const X = (x: number) => ((x - x0) / (x1 - x0 || 1)) * width;
  const Y = (y: number) =>
    height * (1 - FOOTROOM - (1 - HEADROOM - FOOTROOM) * ((y - y0) / (y1 - y0 || 1)));
  const edge = (channel: number, side: -1 | 1) =>
    Math.min(width, Math.max(0, X(xs[channel] + (side * step) / 2)));
  const places: ChannelPlaces = {
    shown: [first, last],
    width,
    height,
    xOf: (channel) => X(Number.isInteger(channel) ? xs[channel] : xs[0] + channel * step),
    edgesOf: ([from, to]) => {
      const [a, b] = [edge(from, -1), edge(to, 1)];
      return [Math.min(a, b), Math.max(a, b)];
    },
    yOf: Y,
    channelAt: (clientX) => {
      const box = svg.current!.getBoundingClientRect();
      const x = x0 + ((clientX - box.left) / box.width) * (x1 - x0);
      return first + (nearestIndex(shownXs, x) ?? 0);
    },
  };
  const { drawn, opened, close, handlers } = useSpectrumGestures(svg, places.channelAt, gestures);
  const selected = drawn ?? band;
  const steps = stepPath(
    values.map((value, i) => (i >= first && i <= last ? value : null)),
    (value, i) => [
      [edge(i, -1), Y(value)],
      [edge(i, 1), Y(value)],
    ],
  );
  return (
    <ChannelPlacesContext value={places}>
      <div className={styles.place} ref={place} data-part="spectrum">
        <svg
          ref={svg}
          className={styles.plot}
          width={width}
          height={height}
          role="img"
          aria-label="The spectrum"
          data-drawing
          data-picks={gestures.onPick || gestures.onSelect ? true : undefined}
          {...handlers}
        >
          <ValueAxis
            ticks={ticks(y0, y1, Math.min(MOST_UP, Math.max(2, Math.floor(height / UP))))}
            yOf={Y}
            width={width}
            strong={hasZero ? 0 : null}
          />
          <BottomAxis
            ticks={ticks(x0, x1, Math.max(2, Math.floor(width / ACROSS)))}
            xOf={X}
            size={[width, height]}
            textOf={(value) => readable(value, 6)}
            title={spectral && unit ? unit : 'channel'}
          />
          <clipPath id={clip}>
            <rect width={width} height={height} />
          </clipPath>
          <g clipPath={`url(#${clip})`}>
            <path className={styles.values} d={steps} />
            {curve && (
              <path
                className={styles.curve}
                d={pathThrough(curve.map(([x, y]) => [X(x), Y(y)] as const))}
              />
            )}
          </g>
          {selected && <BandMark band={selected} />}
          {marks}
        </svg>
        {opened && <PointMenu {...opened} label="The spectrum" onClose={close} />}
        {children}
      </div>
    </ChannelPlacesContext>
  );
}

// The room of a plot that has no spectrum yet
export const SpectrumPlace = () => <div className={styles.place} />;

// The range of the values of some channels of a spectrum (null: all of them),
// with 0 in it ((0, 1) if none has a value)
export function valueRange(
  values: (number | null)[],
  shown: Band | null = null,
): [low: number, high: number] {
  const [first, last] = shown ?? [0, values.length - 1];
  const extent = extentOf(values.slice(first, last + 1));
  return extent ? [Math.min(0, extent[0]), extent[1]] : [0, 1];
}
