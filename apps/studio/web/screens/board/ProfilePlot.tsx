// A profile of the data with those of the models (see Board): the data as
// steps (each channel a bin), with a band of ± their error, or as dots with
// bars of ± their error (each a point, e.g. a pixel along a cut), each
// model as a line in its colour, and under them a strip of the data minus
// each model. It is drawn as the spectra of the Studio are (see
// SpectrumPlot): from edge to edge of its place, its numbers hung about it.
// A line can mark the channel shown elsewhere, which a grip moves; a click
// picks a point, and the one under the pointer is given as it moves.
import { useElementSize } from '@mantine/hooks';
import { useRef } from 'react';
import { niceBelow, tickText, ticks } from '../../components/format';
import { Grip } from '../../components/SpectrumPlot';
import { FOOT } from './layout';
import { short, type BoardModel } from './model';

// The share of the height of the strip of the residuals, the most of it,
// and the gap over it (px)
const STRIP = 0.22;
const STRIP_MOST = 62;
const STRIP_GAP = 14;

// The least width of a plot that has room for the names of its lines, whose
// colours the pictures beside it have too (px)
const NAMED = 320;

// The width of a digit of the numbers of the axis up, and of the space
// beside the pictures that they are in (--pic of the styles; px)
const NUMBER_WIDTH = 7;
const BESIDE = 46;

type Values = (number | null)[];

// A model of a profile: its name, its colour and its values, and whether
// it is a part of a model alone, which leaves no residuals
interface ProfileLine {
  key: string;
  name: string;
  colour: string;
  values: Values;
  part?: boolean;
}

// The lines of the models of a board, of the values of each (by its index)
export function linesOf(models: BoardModel[], values: (model: number) => Values): ProfileLine[] {
  return models.map(({ key, name, colour, part }, m) => ({
    key,
    name: models.length > 1 ? name : name.toLowerCase(),
    colour,
    part,
    values: values(m),
  }));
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
  // Where its points are (e.g. their velocities), and the unit of that
  x: number[];
  unit: string;
  // (none: of an observation without data)
  data: Values | null;
  error?: Values | null;
  dots?: boolean;
  lines: ProfileLine[];
  // Whether 0 is among the values shown (as of a spectrum, not of values
  // along a cut, e.g. velocities)
  isFromZero?: boolean;
  // The point marked (by its index), and what picks another
  channel?: number | null;
  onPick?: (index: number) => void;
  onHover: (index: number | null) => void;
  label: string;
}) {
  const { ref, width, height } = useElementSize();
  const svg = useRef<SVGSVGElement>(null);
  const plotted = Math.max(0, height - FOOT);
  const residuals = data
    ? lines
        .filter((line) => !line.part)
        .map((line) => ({ ...line, values: data.map((d, i) => minus(d, line.values[i])) }))
    : [];
  const strip = residuals.length ? Math.min(STRIP_MOST, plotted * STRIP) : 0;
  const main = strip ? plotted - strip - STRIP_GAP : plotted;
  // (the axis from the outer edges of its first and last points)
  const step = x.length > 1 ? (x[x.length - 1] - x[0]) / (x.length - 1) : 1;
  const half = Math.abs(step) / 2;
  const [x0, x1] = [Math.min(...x) - half, Math.max(...x) + half];
  const X = (value: number) => ((value - x0) / (x1 - x0 || 1)) * width;
  const bounds = (data ?? []).flatMap((d, i) =>
    known(d) && known(error?.[i]) ? [d - error![i]!, d + error![i]!] : [d],
  );
  const all = [
    ...(isFromZero ? [0] : []),
    ...bounds,
    ...lines.flatMap(({ values }) => values),
  ].filter(known);
  const [low, high] = padded(all.length ? [Math.min(...all), Math.max(...all)] : [0, 1]);
  const Y = (value: number) => ((high - value) / (high - low)) * main;
  const most =
    Math.max(0, ...residuals.flatMap(({ values }) => values.filter(known).map(Math.abs))) * 1.1 ||
    1;
  const zero = main + STRIP_GAP + strip / 2;
  const R = (value: number) => zero - (value / most) * (strip / 2);
  const bandOf = (): string => {
    const kept = (data ?? [])
      .map((d, i) => [d, error?.[i], i] as const)
      .filter(([d, e]) => known(d) && known(e));
    const edge = (sign: 1 | -1) =>
      kept.map(([d, e, i]) => `${X(x[i]).toFixed(1)},${Y(d! + sign * e!).toFixed(1)}`);
    return [...edge(1), ...edge(-1).reverse()].join(' ');
  };
  const pointAt = (clientX: number) => {
    const box = svg.current!.getBoundingClientRect();
    const at = x0 + ((clientX - box.left) / box.width) * (x1 - x0);
    return x.reduce(
      (best, value, i) => (Math.abs(value - at) < Math.abs(x[best] - at) ? i : best),
      0,
    );
  };
  const across = ticks(x0, x1, Math.max(2, Math.floor(width / 90)));
  const up = ticks(low, high, Math.max(2, Math.floor(main / 44)));
  const mark = niceBelow(most);
  // (its numbers are in the space beside it, which long ones need more of)
  const longest = Math.max(...up.map((value) => tickText(value, up).length)) * NUMBER_WIDTH + 6;
  return (
    <div
      className="spectrum board-profile"
      ref={ref}
      style={{ marginLeft: Math.max(0, longest - BESIDE) }}
    >
      {/* oxlint-disable-next-line jsx-a11y/no-noninteractive-element-interactions, jsx-a11y/click-events-have-key-events -- the arrow keys step through its channels */}
      <svg
        ref={svg}
        width={width}
        height={plotted}
        role="img"
        aria-label={label}
        data-picks={onPick ? undefined : 'no'}
        onPointerMove={(event) => onHover(pointAt(event.clientX))}
        onPointerLeave={() => onHover(null)}
        onClick={onPick && ((event) => onPick(pointAt(event.clientX)))}
      >
        {/* (what the pointer is over, all of its box) */}
        <rect className="board-ground" width={width} height={plotted} />
        {up.map((value) => (
          <g key={value}>
            <line
              className={value === 0 ? 'zero' : 'grid'}
              x1={0}
              x2={width}
              y1={Y(value)}
              y2={Y(value)}
            />
            <text x={-6} y={Y(value) + 4} textAnchor="end">
              {tickText(value, up)}
            </text>
          </g>
        ))}
        {error && !dots && <polygon className="board-errors" points={bandOf()} />}
        {data && !dots && <path className="board-steps" d={stepsOf(x, data, step, X, Y)} />}
        {data &&
          dots &&
          data.map((d, i) =>
            known(d) ? (
              <g key={i}>
                {known(error?.[i]) && (
                  <line
                    className="board-error"
                    x1={X(x[i])}
                    x2={X(x[i])}
                    y1={Y(d - error![i]!)}
                    y2={Y(d + error![i]!)}
                  />
                )}
                <circle className="board-point" cx={X(x[i])} cy={Y(d)} r={2.4} />
              </g>
            ) : null,
          )}
        {lines.map(({ key, colour, values }) => (
          <path
            key={key}
            className="board-line"
            style={{ stroke: colour }}
            d={lineOf(x, values, X, Y)}
          />
        ))}
        {strip > 0 && (
          <>
            <line className="zero" x1={0} x2={width} y1={zero} y2={zero} />
            {[mark, -mark].map((value) => (
              <text key={value} x={-6} y={R(value) + 4} textAnchor="end">
                {short(value)}
              </text>
            ))}
            {residuals.map(({ key, colour, values }) => (
              <path
                key={key}
                className="board-left"
                style={residuals.length > 1 ? { stroke: colour } : undefined}
                d={dots ? lineOf(x, values, X, R) : stepsOf(x, values, step, X, R)}
              />
            ))}
            <text className="board-named" x={width - 8} y={main + STRIP_GAP + 6} textAnchor="end">
              residual
            </text>
          </>
        )}
        {width >= NAMED &&
          [
            ...(data
              ? [{ key: 'data', name: error ? 'data ± σ' : 'data', colour: undefined }]
              : []),
            ...lines,
          ].map(({ key, name, colour }, i) => (
            <text
              key={key}
              className="board-named"
              x={width - 8}
              y={14 + 15 * i}
              textAnchor="end"
              style={colour ? { fill: colour } : { fill: 'var(--fg)' }}
            >
              {name}
            </text>
          ))}
        {channel !== null && x[channel] !== undefined && (
          <line className="now" x1={X(x[channel])} x2={X(x[channel])} y1={0} y2={plotted} />
        )}
        {across.map((value) => (
          <text
            key={value}
            x={X(value)}
            y={plotted + 15}
            textAnchor={X(value) < 12 ? 'start' : X(value) > width - 12 ? 'end' : 'middle'}
          >
            {tickText(value, across)}
          </text>
        ))}
        <text x={width / 2} y={plotted + 30} textAnchor="middle">
          {unit}
        </text>
      </svg>
      {onPick && channel !== null && x[channel] !== undefined && (
        <Grip
          left={X(x[channel])}
          height={plotted}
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

const known = (value: number | null | undefined): value is number =>
  value != null && Number.isFinite(value);

const minus = (a: number | null, b: number | null) => (known(a) && known(b) ? a - b : null);

// (a little room over a range and under it, so that no peak touches the
// edge of the plot)
function padded([low, high]: [number, number]): [number, number] {
  const room = (high - low) * 0.08 || 1;
  return [low - (low < 0 ? room : room / 2), high + room];
}

// The values of bins as steps, each from its edge to the next, broken where
// there is none
function stepsOf(
  x: number[],
  values: Values,
  step: number,
  X: (x: number) => number,
  Y: (y: number) => number,
): string {
  return values
    .map((value, i) => {
      if (!known(value)) return '';
      const y = Y(value).toFixed(1);
      return `${i && known(values[i - 1]) ? 'L' : 'M'}${X(x[i] - step / 2).toFixed(1)},${y}L${X(x[i] + step / 2).toFixed(1)},${y}`;
    })
    .join('');
}

function lineOf(
  x: number[],
  values: Values,
  X: (x: number) => number,
  Y: (y: number) => number,
): string {
  return values
    .map((value, i) =>
      known(value)
        ? `${i && known(values[i - 1]) ? 'L' : 'M'}${X(x[i]).toFixed(1)},${Y(value).toFixed(1)}`
        : '',
    )
    .join('');
}
