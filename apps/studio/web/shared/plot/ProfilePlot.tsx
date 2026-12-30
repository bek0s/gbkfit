// A profile of the data with the profiles of its models. The data are drawn as steps with a band
// for the errors, or as dots with error bars, e.g. for the pixels along a cut. Each model is a line
// in its own colour. A strip under them shows the data minus each model. A line can mark the
// channel that the map shows, and a grip moves this line. A click picks a point.
import { useElementSize } from '@mantine/hooks';
import { useRef } from 'react';
import { short } from '@/shared/lib/format';
import { roundBelow } from '@/shared/lib/numbers';
import { extentOf, isKnown, nearestIndex, type Value } from '@/shared/lib/series';
import { AxisText, BottomAxis, ValueAxis } from './Axes';
import { Grip, NowLine } from './ChannelMarks';
import { FOOT, HANG } from './frame';
import { bandPath, linePath, stepPath } from './path';
import styles from './ProfilePlot.module.css';
import { ticks, tickText } from './ticks';

// The height of the strip of the residuals, as a fraction of the plot, its largest height (px), and
// the gap over it (px)
const STRIP = 0.22;
const STRIP_MOST = 62;
const STRIP_GAP = 14;

// A narrower plot has no names of its lines. The pictures beside the plot use the same colours
// (px).
const NAMED = 320;

// The least space between two numbers, across and up, and the width of a digit (px)
const ACROSS = 90;
const UP = 44;
const DIGIT = 7;

type Values = readonly Value[];

export interface ProfileLine {
  key: string;
  name: string;
  colour: string;
  values: Values;
  // Whether the line is of one part of a model. The data minus one part have no meaning, so such a
  // line has no residuals.
  part?: boolean;
}

export function ProfilePlot({
  x,
  unit,
  data,
  error = null,
  dots = false,
  lines,
  isFromZero = !dots,
  channel = null,
  onPick,
  onHover,
  label,
}: {
  // The place of each point, e.g. its velocity, and the unit of the places
  x: number[];
  unit: string;
  // null if the observation has no data
  data: Values | null;
  error?: Values | null;
  dots?: boolean;
  lines: ProfileLine[];
  // Whether the range of the values includes 0. It should for a spectrum, but not for e.g. the
  // velocities along a cut.
  isFromZero?: boolean;
  // The index of the marked point, and the function that is called when another point is picked
  channel?: number | null;
  onPick?: (index: number) => void;
  onHover: (index: number | null) => void;
  label: string;
}) {
  const { ref, width, height: whole } = useElementSize();
  const svg = useRef<SVGSVGElement>(null);
  const height = Math.max(0, whole - FOOT);
  const residuals = data
    ? lines
        .filter((line) => !line.part)
        .map((line) => ({ ...line, values: data.map((d, i) => sum(d, line.values[i], -1)) }))
    : [];
  const strip = residuals.length ? Math.min(STRIP_MOST, height * STRIP) : 0;
  const main = strip ? height - strip - STRIP_GAP : height;

  // The axis goes from the outer edge of the first point to the outer edge of the last one
  const step = x.length > 1 ? (x[x.length - 1] - x[0]) / (x.length - 1) : 1;
  const half = Math.abs(step) / 2;
  const [x0, x1] = [Math.min(...x) - half, Math.max(...x) + half];
  const X = (value: number) => ((value - x0) / (x1 - x0 || 1)) * width;
  const pointAt = (clientX: number) => {
    const box = svg.current!.getBoundingClientRect();
    return nearestIndex(x, x0 + ((clientX - box.left) / box.width) * (x1 - x0)) ?? 0;
  };

  // The data minus and plus their error, where both are known
  const bound = (sign: 1 | -1) => (data ?? []).map((d, i) => sum(d, error?.[i], sign));
  const [lower, upper] = [bound(-1), bound(1)];
  const all = [isFromZero ? [0] : [], data ?? [], lower, upper, ...lines.map((l) => l.values)];
  const [low, high] = padded(extentOf(all.flat()) ?? [0, 1]);
  const Y = (value: number) => ((high - value) / (high - low)) * main;

  const stepsOf = (values: Values, y: (value: number) => number) =>
    stepPath(values, (value, i) => [
      [X(x[i] - step / 2), y(value)],
      [X(x[i] + step / 2), y(value)],
    ]);
  const lineOf = (values: Values, y: (value: number) => number) =>
    linePath(values, (value, i) => [X(x[i]), y(value)]);

  const across = ticks(x0, x1, Math.max(2, Math.floor(width / ACROSS)));
  const up = ticks(low, high, Math.max(2, Math.floor(main / UP)));
  // The plot starts further to the right if its numbers are long
  const longest = Math.max(...up.map((value) => tickText(value, up).length)) * DIGIT + 6;
  const marked = channel === null || x[channel] === undefined ? null : X(x[channel]);
  return (
    <div
      className={styles.place}
      ref={ref}
      style={{ marginLeft: Math.max(0, longest - HANG) }}
      data-drawing
    >
      {/* oxlint-disable-next-line jsx-a11y/no-noninteractive-element-interactions, jsx-a11y/click-events-have-key-events -- the arrow keys step through its channels */}
      <svg
        ref={svg}
        className={styles.plot}
        width={width}
        height={height}
        role="img"
        aria-label={label}
        data-picks={onPick ? true : undefined}
        onPointerMove={(event) => onHover(pointAt(event.clientX))}
        onPointerLeave={() => onHover(null)}
        onClick={onPick && ((event) => onPick(pointAt(event.clientX)))}
      >
        {/* An invisible background, so that the pointer is noticed everywhere in the plot */}
        <rect className={styles.ground} width={width} height={height} />
        <ValueAxis ticks={up} yOf={Y} width={width} />
        {data && !dots && (
          <>
            {error && (
              <path
                className={styles.errors}
                d={bandPath(lower, upper, (value, i) => [X(x[i]), Y(value)])}
              />
            )}
            <path className={styles.steps} d={stepsOf(data, Y)} />
          </>
        )}
        {data &&
          dots &&
          data.map((d, i) =>
            isKnown(d) ? (
              <g key={i}>
                {isKnown(error?.[i]) && (
                  <line
                    className={styles.error}
                    x1={X(x[i])}
                    x2={X(x[i])}
                    y1={Y(d - error![i]!)}
                    y2={Y(d + error![i]!)}
                  />
                )}
                <circle className={styles.dot} cx={X(x[i])} cy={Y(d)} r={2.4} />
              </g>
            ) : null,
          )}
        {lines.map(({ key, colour, values }) => (
          <path
            key={key}
            className={styles.line}
            style={{ stroke: colour }}
            d={lineOf(values, Y)}
          />
        ))}
        {strip > 0 && (
          <Residuals
            lines={residuals}
            pathOf={dots ? lineOf : stepsOf}
            top={main + STRIP_GAP}
            width={width}
            height={strip}
          />
        )}
        {width >= NAMED && (
          <Names lines={lines} data={data && (error ? 'data ± σ' : 'data')} right={width - 8} />
        )}
        {marked !== null && <NowLine x={marked} height={height} />}
        <BottomAxis
          ticks={across}
          xOf={X}
          size={[width, height]}
          textOf={(value) => tickText(value, across)}
          title={unit}
        />
      </svg>
      {onPick && channel !== null && marked !== null && (
        <Grip
          left={marked}
          height={height}
          text={`${short(x[channel])} ${unit}`}
          onAt={(clientX) => {
            const now = pointAt(clientX);
            if (now !== channel) onPick(now);
          }}
        />
      )}
    </div>
  );
}

// The strip with the data minus each model, around 0
function Residuals({
  lines,
  pathOf,
  top,
  width,
  height,
}: {
  lines: ProfileLine[];
  pathOf: (values: Values, y: (value: number) => number) => string;
  top: number;
  width: number;
  height: number;
}) {
  const largest = lines.flatMap(({ values }) => values.filter(isKnown).map(Math.abs));
  const most = Math.max(0, ...largest) * 1.1 || 1;
  const zero = top + height / 2;
  const yOf = (value: number) => zero - (value / most) * (height / 2);
  const mark = roundBelow(most);
  return (
    <>
      <line className={styles.zero} x2={width} y1={zero} y2={zero} />
      {[mark, -mark].map((value) => (
        <AxisText key={value} x={-6} y={yOf(value) + 4} textAnchor="end">
          {short(value)}
        </AxisText>
      ))}
      {lines.map(({ key, colour, values }) => (
        <path
          key={key}
          className={styles.residual}
          style={lines.length > 1 ? { stroke: colour } : undefined}
          d={pathOf(values, yOf)}
        />
      ))}
      <text className={styles.name} x={width - 8} y={top + 6} textAnchor="end">
        residual
      </text>
    </>
  );
}

// The names of the lines at the top right, one under the other
function Names({
  lines,
  data,
  right,
}: {
  lines: ProfileLine[];
  // The name of the data; null if there are none
  data: string | null;
  right: number;
}) {
  const named = [...(data ? [{ key: 'data', name: data, colour: 'var(--fg)' }] : []), ...lines];
  return named.map(({ key, name, colour }, i) => (
    <text
      key={key}
      className={styles.name}
      x={right}
      y={14 + 15 * i}
      textAnchor="end"
      style={{ fill: colour }}
    >
      {name}
    </text>
  ));
}

// a + b or a - b; null if one of the two is not known
const sum = (a: Value, b: Value, sign: 1 | -1) => (isKnown(a) && isKnown(b) ? a + sign * b : null);

// A range with some space over and under it, so that no peak touches the edge of the plot
function padded([low, high]: [number, number]): [number, number] {
  const room = (high - low) * 0.08 || 1;
  return [low - (low < 0 ? room : room / 2), high + room];
}
