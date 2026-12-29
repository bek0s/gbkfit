// A parameter of several values (e.g. one per ring) as a row of the sheet
// of a galaxy: a box that sets them all, and a small curve of them; opened,
// their graph, whose points are dragged (or drawn across, as with a pen), a
// box and a slider for all of them, and a table of them, each typed, or a
// column of them pasted.
import { useElementSize } from '@mantine/hooks';
import { useRef, useState, type PointerEvent, type ReactNode } from 'react';
import { elementValues, naturalSpan, sliderReach, type Param } from '@/entities/parameter/params';
import { placeIn, useSpan, valueIn } from '@/features/parameters/ParamRow';
import { PasteColumns, ValuesTable } from '@/features/parameters/ValuesTable';
import { readable, significant, ticks } from '@/shared/lib/format';
import { unitText } from '@/shared/lib/units';
import { isValid, rangeText, settled, snap } from '@/shared/lib/values';
import { NumberInput, Row, Track } from '@/shared/ui/field/fields';

// (more values than this have no graph, nor points on their small curve)
const MOST_POINTS = 64;

export function ValuesRow({
  param,
  values: given,
  title,
  note,
  field,
  rings,
  current,
  open,
  onOpen,
  onValues,
  onText,
}: {
  param: Param;
  // (one for all, or one each; none: its default)
  values: number[];
  title: ReactNode;
  note?: ReactNode;
  // The half-width of the field of the view (arcsec), for the reach of
  // lengths and positions
  field: number;
  // The radii of the rings of its component
  rings: number[] | null;
  current?: boolean;
  open: boolean;
  onOpen: () => void;
  // (the edits of one gesture, e.g. a drag, one step of history)
  onValues: (values: number[], gesture: string) => void;
  onText: (expression: string) => void;
}) {
  const values = elementValues(
    given.length ? given : [param.default ?? sliderReach(param, field).min],
    param.size,
  );
  // (the graph and the slider reach as far as the values do, or as the
  // slider of one value would)
  const largest = values.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a));
  const { span, again } = useSpan(largest, () => naturalSpan(param, largest, field), param.name);
  const reach: [number, number] = [Math.min(span[0], ...values), Math.max(span[1], ...values)];
  const radii = rings?.length === param.size ? rings : null;
  const all = radii ? 'All the rings' : 'All the values';
  const unit = unitText(param.unit);
  const uniform = values.every((v) => v === values[0]);
  const atDefault = uniform && values[0] === param.default;
  const box = {
    valid: (v: number) => isValid(v, param),
    allowed: rangeText(param.range),
    settled: true,
  };
  const setAll = (value: number) => {
    const v = settled(value, param);
    if (v !== null) onValues(Array(param.size).fill(v), param.name);
  };
  const boxOfAll = (
    <NumberInput
      {...box}
      value={uniform ? values[0] : undefined}
      placeholder="mixed"
      label={`${param.title ?? param.name}: ${all.toLowerCase()}`}
      onChange={setAll}
      onText={onText}
      onDone={again}
    />
  );
  const paste = (_: number, pasted: (number | undefined)[]) => {
    const wrong = pasted.find((v) => v !== undefined && !isValid(v, param));
    if (wrong !== undefined) return `${readable(wrong, 5)}: it can be ${box.allowed}`;
    onValues(
      values.map((v, i) => pasted[i] ?? v),
      `${param.name}/pasted`,
    );
    return null;
  };
  return (
    <>
      <Row
        title={title}
        titleProps={{
          title: [
            param.desc,
            `${param.name}, ${radii ? 'a value per ring' : `${param.size} values`}`,
          ]
            .filter(Boolean)
            .join('\n'),
        }}
        unit={unit}
        sub={note}
        open={open}
        onOpen={onOpen}
        current={current}
        box={boxOfAll}
        beside={
          <SmallCurve
            values={values}
            places={radii}
            reach={reach}
            title={`${param.size} ${radii ? 'rings' : 'values'}, ${readable(values[0], 3)} … ${significant(values.at(-1)!, 3)}${unit ? ` ${unit}` : ''}`}
          />
        }
      />
      {open && (
        <PasteColumns size={param.size} radii={radii} onPaste={paste}>
          <div className="gm-values">
            {param.size <= MOST_POINTS && (
              <Graph
                param={param}
                values={values}
                radii={radii}
                reach={reach}
                unit={unit}
                onValues={(next) => onValues(next, `${param.name}/graph`)}
              />
            )}
            <Row
              data-line={0}
              title={all}
              box={boxOfAll}
              beside={
                <>
                  <Track
                    at={placeIn(reach, values.reduce((a, b) => a + b, 0) / values.length)}
                    label={all}
                    onAt={(at) => setAll(valueIn(reach, at))}
                  />
                  {param.default !== null && (
                    <button
                      type="button"
                      className="sh-icon"
                      title={`Back to ${readable(param.default, 4)}`}
                      aria-label={`${all}: back to ${readable(param.default, 4)}`}
                      disabled={atDefault}
                      onClick={() => setAll(param.default!)}
                    >
                      ↺
                    </button>
                  )}
                </>
              }
            />
            <ValuesTable
              size={param.size}
              radii={radii}
              cells={(i) => (
                <NumberInput
                  {...box}
                  value={values[i]}
                  label={`${param.name}: ${radii ? `at ${radii[i]}″` : `value ${i + 1}`}`}
                  onChange={(v) =>
                    onValues(values.with(i, settled(v, param) ?? v), `${param.name}/${i}`)
                  }
                />
              )}
            />
          </div>
        </PasteColumns>
      )}
    </>
  );
}

// The place of each value along a curve of them, from 0 to 1: by the radii
// of their rings, else evenly
function placesOf(values: number[], radii: number[] | null): number[] {
  const at = radii ?? values.map((_, i) => i);
  const span = at[at.length - 1] - at[0] || 1;
  return at.map((place) => (place - at[0]) / span);
}

// The values as a small curve, in the place of a slider
function SmallCurve({
  values,
  places: radii,
  reach: [low, high],
  title,
}: {
  values: number[];
  places: number[] | null;
  reach: [number, number];
  title: string;
}) {
  const [width, height, edge] = [90, 18, 3];
  const x = placesOf(values, radii).map((at) => edge + at * (width - 2 * edge));
  const y = values.map(
    (v) => height - edge - ((v - low) / (high - low || 1)) * (height - 2 * edge),
  );
  return (
    <span className="gm-small-curve" title={title}>
      <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
        <path d={`M${x.map((at, i) => `${at.toFixed(1)},${y[i].toFixed(1)}`).join('L')}`} />
        {values.length <= MOST_POINTS && (
          <path
            className="gm-small-points"
            d={x.map((at, i) => `M${at.toFixed(1)},${y[i].toFixed(1)}h0`).join('')}
          />
        )}
      </svg>
    </span>
  );
}

// The room of the numbers of a graph, under it and at its left (px), and
// its height
const ROOM = { left: 40, right: 8, top: 8, bottom: 22 };
const HEIGHT = 136;

// The graph of the values (at the radii of their rings; else in their
// order), over the values that it reaches: a point per value, dragged up
// and down; a drag across draws them. Under it, the value pointed at.
function Graph({
  param,
  values,
  radii,
  reach: [low, high],
  unit,
  onValues,
}: {
  param: Param;
  values: number[];
  radii: number[] | null;
  reach: [number, number];
  unit: string;
  onValues: (values: number[]) => void;
}) {
  const { ref, width } = useElementSize();
  const [hover, setHover] = useState<number | null>(null);
  const drawing = useRef<{ last: number; values: number[] } | null>(null);
  const [wide, tall] = [width - ROOM.left - ROOM.right, HEIGHT - ROOM.top - ROOM.bottom];
  const x = placesOf(values, radii).map((at) => ROOM.left + at * wide);
  const y = (v: number) => ROOM.top + ((high - v) / (high - low || 1)) * tall;
  // (one that the parameter cannot take, e.g. an end that its range leaves
  // out: the value stays)
  const valueAt = (py: number, value: number) => {
    const at = Math.max(0, Math.min(1, (py - ROOM.top) / tall));
    const dragged = snap(high - at * (high - low), [low, high]);
    return isValid(dragged, param) ? dragged : value;
  };
  const nearestTo = (px: number) =>
    x.reduce((best, at, i) => (Math.abs(at - px) < Math.abs(x[best] - px) ? i : best), 0);
  const pointer = (event: PointerEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top] as const;
  };
  const down = (event: PointerEvent<SVGSVGElement>) => {
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    const [px, py] = pointer(event);
    const i = nearestTo(px);
    const next = values.with(i, valueAt(py, values[i]));
    drawing.current = { last: i, values: next };
    onValues(next);
  };
  const move = (event: PointerEvent<SVGSVGElement>) => {
    const [px, py] = pointer(event);
    const i = nearestTo(px);
    setHover(i);
    const draw = drawing.current;
    if (!draw) return;
    const next = [...draw.values];
    const v = valueAt(py, next[i]);
    // (the values passed over since the last move: on the line from the
    // last to this one)
    const [from, before] = [draw.last, next[draw.last]];
    for (let j = Math.min(from, i); j <= Math.max(from, i); j++)
      next[j] = from === i ? v : before + ((v - before) * (j - from)) / (i - from);
    drawing.current = { last: i, values: next };
    onValues(next);
  };
  const end = () => {
    drawing.current = null;
  };
  const [first, last] = radii ? [radii[0], radii[radii.length - 1]] : [1, values.length];
  const across = ticks(first, last, 4).filter((at) => radii || Number.isInteger(at));
  return (
    <div className="gm-graph" ref={ref} title="Drag a point, or draw across them">
      {width > 0 && (
        <svg
          width={width}
          height={HEIGHT}
          onPointerDown={down}
          onPointerMove={move}
          onPointerUp={end}
          onPointerCancel={end}
          onPointerLeave={() => drawing.current === null && setHover(null)}
        >
          <rect x={ROOM.left} y={ROOM.top} width={wide} height={tall} />
          {ticks(low, high, 4).map((v) => (
            <text key={v} x={ROOM.left - 6} y={y(v)} dominantBaseline="central" textAnchor="end">
              {readable(v, 4)}
            </text>
          ))}
          {across.map((at) => (
            <text
              key={at}
              x={ROOM.left + ((at - first) / (last - first || 1)) * wide}
              y={HEIGHT - 4}
              textAnchor="middle"
            >
              {significant(at, 4)}
              {radii && '″'}
            </text>
          ))}
          {low < 0 && high > 0 && (
            <line x1={ROOM.left} x2={width - ROOM.right} y1={y(0)} y2={y(0)} />
          )}
          <path
            d={`M${x.map((at, i) => `${at.toFixed(1)},${y(values[i]).toFixed(1)}`).join('L')}`}
          />
          {x.map((at, i) => (
            <circle
              key={i}
              data-on={hover === i || undefined}
              cx={at}
              cy={y(values[i])}
              r={hover === i ? 5 : 3.5}
            />
          ))}
        </svg>
      )}
      <p>
        {hover !== null &&
          `${radii ? `Ring at ${significant(radii[hover], 4)}″` : `Value ${hover + 1}`}: ${readable(values[hover], 4)}${unit.length > 1 ? ' ' : ''}${unit}`}
      </p>
    </div>
  );
}
