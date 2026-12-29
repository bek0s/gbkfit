// A spectrum: its values against the coordinates of its channels along its
// spectral axis (or their numbers, if unknown), as steps (each channel a
// bin, to its edges halfway to its neighbours), with a line at the channel
// shown, if one is. As wide and as tall as its place, the plot itself from
// edge to edge, so that it lines up with the map over it: the round values
// of its range (given, or else that of the values shown, with 0; see
// valueRange) hang at its left, those of its axis under it, with their
// unit. It shows a window of its channels (all of them by default; the
// range of its values is that of the window), which the wheel asks to zoom
// about a channel. A click picks the nearest channel, and a drag a band of
// channels (first and last, inclusive), which is shown with the channels
// out of it dimmed. Another band (e.g. a crop) can be marked by its edges,
// its width at a level (e.g. at half its peak: its FWHM) and another curve
// drawn over it (e.g. the LSF of its instrument). A line marks 0, unless
// it means nothing (e.g. on a log scale, where 0 is the peak).
// The line of the channel shown can have a grip, at its top, that a drag
// moves along the channels shown (scrubs); the channel out of the window,
// an arrow at the edge it is beyond points to it, and a click on it shows
// it. A right click opens a menu of what can be done there (e.g. zoom), if
// any.
import { useElementSize } from '@mantine/hooks';
import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import type { Width } from '@/shared/lib/contour';
import { channelCoordinate, readable, tickText, ticks } from '@/shared/lib/format';
import { PointMenu, type MenuEntry } from '@/shared/ui/overlay/overlays';

// The room under the plot, of the values of its axis and their unit (px)
const FOOT = 34;

// (the room left over the top of the range and under its bottom, a
// fraction of the plot, so that a peak does not touch its edge, as on the
// cuts of a map)
const HEADROOM = 0.1;
const FOOTROOM = 0.04;

// How far the pointer moves (in screen pixels) before a click is a drag
const DRAG = 4;

export function SpectrumPlot({
  values,
  spectral,
  unit,
  channel,
  band = null,
  marked = null,
  window = null,
  limits = null,
  width = null,
  curve = null,
  zero = true,
  onPick,
  onBand,
  onZoom,
  onScrub,
  onReveal,
  menu,
  children,
}: {
  values: (number | null)[];
  spectral: number[] | null;
  unit: string | null;
  // (the channel shown; null: none)
  channel: number | null;
  band?: [number, number] | null;
  marked?: [number, number] | null;
  // The channels shown (first and last, inclusive; null: all), and how the
  // wheel zooms about a channel (by a factor: above 1 in, below 1 out)
  window?: [number, number] | null;
  // The range of the values shown (low, high; null: that of the values)
  limits?: [number, number] | null;
  // The width at a level, and what is said of it at its end
  width?: (Width & { label?: string }) | null;
  // (its points: a coordinate of the axis, and a value)
  curve?: [number, number][] | null;
  zero?: boolean;
  onPick?: (channel: number) => void;
  onBand?: (band: [number, number]) => void;
  onZoom?: (channel: number, factor: number) => void;
  // How the grip of the channel shown moves it (none: no grip), and how the
  // arrow to it, out of the window, shows it
  onScrub?: (channel: number) => void;
  onReveal?: (channel: number) => void;
  // What a right click can do, at the channel under it (none: the menu of
  // the browser)
  menu?: (channel: number) => MenuEntry[];
  // What shows over the plot (e.g. its zoom buttons)
  children?: ReactNode;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const { ref: place, width: plotWidth, height } = useElementSize();
  const plotHeight = Math.max(0, height - FOOT);
  const clip = useId();
  const press = useRef<{ channel: number; at: number } | null>(null);
  const [dragged, setDragged] = useState<[number, number] | null>(null);
  // (the menu of a right click: where, in the box of the plot, and what)
  const [opened, setOpened] = useState<{ at: [number, number]; entries: MenuEntry[] } | null>(null);
  const xs = spectral ?? values.map((_, i) => i);
  const [i0, i1] = window ?? [0, values.length - 1];
  const inWindow = (i: number) => i >= i0 && i <= i1;
  const shownXs = xs.slice(i0, i1 + 1);
  // (the width of a channel; the axis runs from the outer edges of the
  // channels shown)
  const step = xs.length > 1 ? (xs[xs.length - 1] - xs[0]) / (xs.length - 1) : 1;
  const half = Math.abs(step) / 2;
  const [x0, x1] = [Math.min(...shownXs) - half, Math.max(...shownXs) + half];
  const [y0, y1] = limits !== null && limits[1] > limits[0] ? limits : valueRange(values, window);
  const X = (x: number) => ((x - x0) / (x1 - x0 || 1)) * plotWidth;
  const Y = (y: number) =>
    plotHeight * (1 - FOOTROOM - (1 - HEADROOM - FOOTROOM) * ((y - y0) / (y1 - y0 || 1)));
  // The edges of a channel, halfway to its neighbours, on the plot
  const edge = (i: number, side: -1 | 1) =>
    Math.min(plotWidth, Math.max(0, X(xs[i] + (side * step) / 2)));
  // (each channel a step from edge to edge; a channel without a value
  // breaks the line)
  const lines: string[] = [];
  let line: string[] = [];
  for (let i = i0; i <= i1; i++) {
    const value = values[i];
    if (value === null) {
      if (line.length) lines.push(line.join(' '));
      line = [];
    } else {
      const y = Y(value).toFixed(1);
      line.push(`${edge(i, -1).toFixed(1)},${y}`, `${edge(i, 1).toFixed(1)},${y}`);
    }
  }
  if (line.length) lines.push(line.join(' '));
  // The channel of the window nearest a point of the screen
  const channelAt = (clientX: number) => {
    const box = svg.current!.getBoundingClientRect();
    const x = x0 + ((clientX - box.left) / box.width) * (x1 - x0);
    let best = i0;
    for (let i = i0; i <= i1; i++) if (Math.abs(xs[i] - x) < Math.abs(xs[best] - x)) best = i;
    return best;
  };
  // (the wheel zooms, without scrolling the page: a listener that is not
  // passive, which reads the latest window through a ref)
  const zoom = useRef<(event: WheelEvent) => void>(() => {});
  zoom.current = (event) => {
    if (onZoom === undefined) return;
    event.preventDefault();
    onZoom(channelAt(event.clientX), event.deltaY < 0 ? 1.25 : 0.8);
  };
  useEffect(() => {
    const element = svg.current;
    const listener = (event: WheelEvent) => zoom.current(event);
    element?.addEventListener('wheel', listener, { passive: false });
    return () => element?.removeEventListener('wheel', listener);
  }, []);
  const valueTicks = ticks(y0, y1, Math.min(6, Math.max(2, Math.floor(plotHeight / 36))));
  const axisTicks = ticks(x0, x1, Math.max(2, Math.floor(plotWidth / 60)));
  const shown = dragged ?? band;
  const [left, right] = shown
    ? [
        Math.min(edge(shown[0], -1), edge(shown[1], 1)),
        Math.max(edge(shown[0], -1), edge(shown[1], 1)),
      ]
    : [0, 0];
  return (
    <div className="spectrum" ref={place}>
      {/* oxlint-disable-next-line jsx-a11y/no-noninteractive-element-interactions -- the arrow keys step through its channels */}
      <svg
        ref={svg}
        width={plotWidth}
        height={plotHeight}
        role="img"
        aria-label="The spectrum"
        data-still={(!onPick && !onBand) || undefined}
        onPointerDown={(event) => {
          if (event.button !== 0) return;
          event.currentTarget.setPointerCapture(event.pointerId);
          press.current = { channel: channelAt(event.clientX), at: event.clientX };
        }}
        onPointerMove={(event) => {
          const start = press.current;
          if (start === null || onBand === undefined) return;
          if (dragged !== null || Math.abs(event.clientX - start.at) > DRAG) {
            const now = channelAt(event.clientX);
            setDragged([Math.min(start.channel, now), Math.max(start.channel, now)]);
          }
        }}
        onPointerUp={(event) => {
          const start = press.current;
          press.current = null;
          if (start === null) return;
          // (the band to where the pointer is let go: the last drawn may
          // lag behind it)
          const now = channelAt(event.clientX);
          if (dragged !== null)
            onBand?.([Math.min(start.channel, now), Math.max(start.channel, now)]);
          else onPick?.(now);
          setDragged(null);
        }}
        onPointerCancel={() => {
          press.current = null;
          setDragged(null);
        }}
        onContextMenu={(event) => {
          const entries = menu?.(channelAt(event.clientX)) ?? [];
          if (entries.length === 0) return;
          event.preventDefault();
          const box = event.currentTarget.getBoundingClientRect();
          setOpened({ at: [event.clientX - box.left, event.clientY - box.top], entries });
        }}
      >
        {shown && (
          <>
            <rect className="out" x={0} y={0} width={Math.max(0, left)} height={plotHeight} />
            <rect
              className="out"
              x={right}
              y={0}
              width={Math.max(0, plotWidth - right)}
              height={plotHeight}
            />
          </>
        )}
        {marked &&
          [edge(marked[0], -1), edge(marked[1], 1)].map((x, i) => (
            <line key={i} className="marked" x1={x} x2={x} y1={0} y2={plotHeight} />
          ))}
        {valueTicks.map((value) => (
          <g key={value}>
            <line
              className={zero && value === 0 ? 'zero' : 'grid'}
              x1={0}
              x2={plotWidth}
              y1={Y(value)}
              y2={Y(value)}
            />
            <text x={-6} y={Y(value) + 4} textAnchor="end">
              {tickText(value, valueTicks)}
            </text>
          </g>
        ))}
        {axisTicks.map((value) => (
          <text
            key={value}
            x={X(value)}
            y={plotHeight + 15}
            textAnchor={X(value) < 12 ? 'start' : X(value) > plotWidth - 12 ? 'end' : 'middle'}
          >
            {readable(value, 6)}
          </text>
        ))}
        <text x={plotWidth / 2} y={plotHeight + 30} textAnchor="middle">
          {spectral && unit ? unit : 'channel'}
        </text>
        {width !== null && (
          <>
            <line
              className="width"
              x1={X(xs[0] + width.from * step)}
              x2={X(xs[0] + width.to * step)}
              y1={Y(width.level)}
              y2={Y(width.level)}
            />
            <text x={X(xs[0] + width.to * step) + 10} y={Y(width.level) - 5}>
              {width.label}
            </text>
          </>
        )}
        {channel !== null && inWindow(channel) && (
          <line className="now" x1={X(xs[channel])} x2={X(xs[channel])} y1={0} y2={plotHeight} />
        )}
        <clipPath id={clip}>
          <rect x={0} y={0} width={plotWidth} height={plotHeight} />
        </clipPath>
        <g clipPath={`url(#${clip})`}>
          {lines.map((points, i) => (
            <polyline key={i} points={points} />
          ))}
          {curve && (
            <polyline
              className="curve"
              points={curve.map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join(' ')}
            />
          )}
        </g>
      </svg>
      {onScrub &&
        channel !== null &&
        (inWindow(channel) ? (
          <Grip
            left={X(xs[channel])}
            height={plotHeight}
            text={
              spectral
                ? `${readable(channelCoordinate(spectral, channel) ?? NaN, 4)}${unit ? ` ${unit}` : ''}`
                : `channel ${channel}`
            }
            onAt={(clientX) => {
              const now = channelAt(clientX);
              if (now !== channel) onScrub(now);
            }}
          />
        ) : (
          <button
            type="button"
            className="spectrum-off"
            data-side={channel < i0 ? 'left' : 'right'}
            style={{ top: plotHeight / 2 }}
            title={`The channel shown (${channel}) is ${channel < i0 ? 'before' : 'after'} these: show it`}
            onClick={() => onReveal?.(channel)}
          >
            {channel < i0 ? '‹' : '›'}
          </button>
        ))}
      {opened && (
        <PointMenu
          at={opened.at}
          entries={opened.entries}
          label="The spectrum"
          onClose={() => setOpened(null)}
        />
      )}
      {children}
    </div>
  );
}

// The grip of the line of the channel shown, at its top, which a drag moves
// (to where the pointer is on the screen), a bubble then naming the channel
export function Grip({
  left,
  height,
  text,
  onAt,
}: {
  left: number;
  height: number;
  text: string;
  onAt: (clientX: number) => void;
}) {
  const [dragged, setDragged] = useState(false);
  return (
    <span
      className="spectrum-grip"
      style={{ left, height }}
      title="Drag: the channel shown (← → step)"
      onPointerDown={(event) => {
        if (event.button !== 0) return;
        event.preventDefault();
        event.currentTarget.setPointerCapture(event.pointerId);
        setDragged(true);
      }}
      onPointerMove={(event) => dragged && onAt(event.clientX)}
      onPointerUp={() => setDragged(false)}
      onPointerCancel={() => setDragged(false)}
    >
      {dragged && <span className="spectrum-bubble">{text}</span>}
    </span>
  );
}

// The range of the values of the channels of a window of a spectrum (all of
// them by default), with 0 in it ((0, 1) if none has a value)
export function valueRange(
  values: (number | null)[],
  window: [number, number] | null = null,
): [number, number] {
  const [i0, i1] = window ?? [0, values.length - 1];
  const finite = values.slice(i0, i1 + 1).filter((v): v is number => v !== null);
  return finite.length ? [Math.min(0, ...finite), Math.max(...finite)] : [0, 1];
}
