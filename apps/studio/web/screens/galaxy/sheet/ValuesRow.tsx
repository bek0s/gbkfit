// The row of a parameter with several values, e.g. one per ring. Its box sets all the values at
// once, and a small curve shows them. Unfolded, there are also a graph whose points can be dragged,
// or drawn with one stroke, a slider for all the values, and a table where a whole column can be
// pasted.
import { useElementSize } from '@mantine/hooks';
import { useRef, useState, type PointerEvent, type ReactNode } from 'react';
import type { Param } from '@/entities/parameter/param';
import { naturalSpan, sliderReach } from '@/entities/parameter/ranges';
import { elementValues } from '@/entities/parameter/setting';
import { defaultText, useSpan } from '@/features/parameters/ParamRow';
import { SpanSlider } from '@/features/parameters/SpanSlider';
import { PasteColumns, ValuesTable } from '@/features/parameters/ValuesTable';
import { readable, significant } from '@/shared/lib/format';
import { nearestIndex } from '@/shared/lib/series';
import { unitText } from '@/shared/lib/units';
import { isValid, rangeText, settled, snap } from '@/shared/lib/values';
import { pathThrough } from '@/shared/plot/path';
import { ticks } from '@/shared/plot/ticks';
import { IconButton } from '@/shared/ui/button/IconButton';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { Row } from '@/shared/ui/sheet/Row';
import styles from './ValuesRow.module.css';

// With more values than this there is no graph, and the small curve has no points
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
  // One value for all, or one each; empty if the default holds
  values: number[];
  title: ReactNode;
  note?: ReactNode;
  // The half-width of the field in arcsec, for the reach of lengths and positions
  field: number;
  // The radii of the rings of the component
  rings: number[] | null;
  current?: boolean;
  open: boolean;
  onOpen: () => void;
  onValues: (values: number[]) => void;
  onText: (expression: string) => void;
}) {
  const values = elementValues(
    given.length ? given : [param.default ?? sliderReach(param, field).min],
    param.size,
  );
  // The graph and the slider reach as far as the slider of a single value would, and further if a
  // value is beyond that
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
    allowed: rangeText(param.valid_range),
    settled: true,
  };
  const setAll = (value: number) => {
    const v = settled(value, param);
    if (v !== null) onValues(Array(param.size).fill(v));
  };
  const boxOfAll = (
    <NumberInput
      {...box}
      value={uniform && given.length > 0 ? values[0] : undefined}
      placeholder={given.length > 0 ? 'mixed' : defaultText(param)}
      label={`${param.title ?? param.name}: ${all.toLowerCase()}`}
      onChange={setAll}
      onText={onText}
      onDone={again}
    />
  );
  const paste = (_: number, pasted: (number | undefined)[]) => {
    const wrong = pasted.find((v) => v !== undefined && !isValid(v, param));
    if (wrong !== undefined) return `${readable(wrong, 5)}: it can be ${box.allowed}`;
    onValues(values.map((v, i) => pasted[i] ?? v));
    return null;
  };
  return (
    <>
      <Row
        label={title}
        about={[
          param.description,
          `${param.name}, ${radii ? 'a value per ring' : `${param.size} values`}`,
        ]
          .filter(Boolean)
          .join('\n')}
        unit={unit}
        note={note}

        disclosure={{ open, onToggle: onOpen }}
        current={current}
        control={
          <>
            {boxOfAll}
            <SmallCurve
              values={values}
              places={radii}
              reach={reach}
              title={`${param.size} ${radii ? 'rings' : 'values'}, ${readable(values[0], 3)} … ${significant(values.at(-1)!, 3)}${unit ? ` ${unit}` : ''}`}
            />
          </>
        }
      />
      {open && (
        <PasteColumns size={param.size} radii={radii} onPaste={paste}>
          <div className={styles.values}>
            {param.size <= MOST_POINTS && (
              <Graph
                param={param}
                values={values}
                radii={radii}
                reach={reach}
                unit={unit}
                onValues={onValues}
              />
            )}
            <Row
              data-line={0}
              label={all}
              control={
                <>
                  {boxOfAll}
                  <>
                    <SpanSlider
                      span={reach}
                      value={values.reduce((a, b) => a + b, 0) / values.length}
                      label={all}
                      onChange={setAll}
                    />
                    {param.default !== null && (
                      <IconButton
                        size="row"
                        title={`Back to ${readable(param.default, 4)}`}
                        label={`${all}: back to ${readable(param.default, 4)}`}
                        disabled={atDefault}
                        onClick={() => setAll(param.default!)}
                      >
                        ↺
                      </IconButton>
                    )}
                  </>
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
                  onChange={(v) => onValues(values.with(i, settled(v, param) ?? v))}
                />
              )}
            />
          </div>
        </PasteColumns>
      )}
    </>
  );
}

// Where each value is along a curve, from 0 to 1: at the radius of its ring, or evenly spaced
function placesOf(values: number[], radii: number[] | null): number[] {
  const at = radii ?? values.map((_, i) => i);
  const span = at[at.length - 1] - at[0] || 1;
  return at.map((place) => (place - at[0]) / span);
}

// The values as a small curve, in place of a slider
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
    <span className={styles.curve} title={title}>
      <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
        <path d={pathThrough(x.map((at, i) => [at, y[i]]))} />
        {values.length <= MOST_POINTS && (
          <path
            className={styles.points}
            d={x.map((at, i) => `M${at.toFixed(1)},${y[i].toFixed(1)}h0`).join('')}
          />
        )}
      </svg>
    </span>
  );
}

// The margins of the graph, which hold its numbers, and its height, in px
const ROOM = { left: 40, right: 8, top: 8, bottom: 22 };
const HEIGHT = 136;

// The graph of the values against the radii of the rings, or against their order. A point is
// dragged up and down, and a drag across the graph draws all the values that it passes. The value
// under the pointer is written under the graph.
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
  // If the parameter cannot take the dragged value, e.g. an excluded end of its range, the old
  // value stays
  const valueAt = (py: number, value: number) => {
    const at = Math.max(0, Math.min(1, (py - ROOM.top) / tall));
    const dragged = snap(high - at * (high - low), [low, high]);
    return isValid(dragged, param) ? dragged : value;
  };
  const nearestTo = (px: number) => nearestIndex(x, px) ?? 0;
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
    // The pointer may have passed several values since its last move. They get values on the line
    // between the two moves.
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
    <div className={styles.graph} ref={ref} title="Drag a point, or draw across them">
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
          <path d={pathThrough(x.map((at, i) => [at, y(values[i])]))} />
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
