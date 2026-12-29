// Curves along a radius, drawn on one plot that fills its place: each its
// label, colour and dash, the unit over the axis of values, a key under
// the plot (of curves of components, their colours and, apart, what their
// dashes mean; of others, each), and a readout of every curve at the
// radius under the pointer; the rings of a component marked on the axis of
// radii. What the curves are is up to the views (e.g. Profiles).
import { useElementSize } from '@mantine/hooks';
import { useState } from 'react';
import { readable } from '@/shared/lib/format';
import { nearestIndex } from '@/shared/lib/series';
import { Note } from '@/shared/ui/state/Note';
import { INSET } from './frame';
import { bandPath, linePath } from './path';
import { ticks, tickText } from './ticks';

// (a unit of fewer characters ends where the numbers under it do)
const SHORT = 7;

const RADIUS = { name: 'radius', unit: '″' };

// The most decades of a logarithmic axis, below its highest value
const LOG_DECADES = 5;

export interface Curve {
  name: string;
  label: string;
  // Of a curve of a component: the component (its colour in the key) and
  // what the curve is of it (its dash in the key, e.g. 'radial')
  group?: string;
  meaning?: string;
  // A token of its colour (e.g. 'cat1'; or a colour of CSS, e.g.
  // 'var(--cat1)'), its dash and width
  colour: string;
  values: (number | null)[];
  dash?: string;
  width?: number;
  // Its own radii (arcsec), if not those of the plot (e.g. of rings)
  radius?: (number | null)[];
  // A band about it (e.g. of 1 sigma of a posterior), its low and high
  // values at its radii
  band?: { low: (number | null)[]; high: (number | null)[] };
}

// The colour of CSS of a curve: of its token, or as given
function paintOf(colour: string): string {
  return /^(#|rgb|hsl|(var|color-mix)\()/.test(colour) ? colour : `var(--${colour})`;
}

export function CurvePlot({
  curves,
  radius,
  rings = null,
  unit,
  empty: emptyText,
  log = false,
  across = RADIUS,
}: {
  curves: Curve[];
  // The radii of the curves (arcsec), and those of the rings to mark
  radius: (number | null)[];
  rings?: number[] | null;
  // The unit of the values, under the readout
  unit: string;
  // What shows without curves
  empty: string;
  // Whether the values are on a logarithmic axis (of decades, from at
  // most LOG_DECADES below the highest value; values at or below 0 not
  // drawn)
  log?: boolean;
  // What the radii are, if they are not radii
  across?: { name: string; unit: string };
}) {
  const { ref, width, height } = useElementSize();
  const keyed = curves.filter((c) => c.group !== undefined);
  const groups = [...new Map(keyed.map((c) => [c.group!, c.colour])).entries()];
  const meanings = [
    ...new Map(keyed.filter((c) => c.meaning !== undefined).map((c) => [c.meaning!, c])).values(),
  ];
  const loose = curves.filter((c) => c.group === undefined);
  const [at, setAt] = useState<number | null>(null);
  const radiusOf = (c: Curve) => c.radius ?? radius;
  let high = 0;
  let low = 0;
  let rmax = 0;
  for (const c of curves) {
    for (const v of [...c.values, ...(c.band?.high ?? []), ...(c.band?.low ?? [])])
      if (v !== null && Number.isFinite(v)) [high, low] = [Math.max(high, v), Math.min(low, v)];
    for (const r of radiusOf(c)) if (r !== null) rmax = Math.max(rmax, r);
  }
  // (on a log axis: the decades from the lowest positive value, at most
  // LOG_DECADES below the highest, to the highest)
  const positive = log
    ? curves.flatMap((c) =>
        c.values.filter((v): v is number => v !== null && Number.isFinite(v) && v > 0),
      )
    : [];
  const decades = positive.length
    ? [
        Math.max(
          Math.floor(Math.log10(Math.min(...positive))),
          Math.ceil(Math.log10(Math.max(...positive))) - LOG_DECADES,
        ),
        Math.ceil(Math.log10(Math.max(...positive))),
      ]
    : [0, 1];
  if (decades[1] === decades[0]) decades[0] -= 1;
  const empty = curves.length === 0 || rmax === 0 || (log ? positive.length === 0 : high === low);
  const yTicks = empty
    ? []
    : log
      ? Array.from({ length: decades[1] - decades[0] + 1 }, (_, i) => 10 ** (decades[0] + i))
      : ticks(low, high * 1.06, 4);
  const top = yTicks.length ? Math.max(high * 1.06, yTicks[yTicks.length - 1]) : 1;
  const plotW = Math.max(10, width - INSET.left - INSET.right);
  const plotH = Math.max(10, height - INSET.top - INSET.bottom);
  const x = (r: number) => INSET.left + (r / (rmax || 1)) * plotW;
  const y = log
    ? (v: number) =>
        INSET.top +
        ((decades[1] - Math.log10(Math.max(v, 10 ** decades[0]))) / (decades[1] - decades[0])) *
          plotH
    : (v: number) => INSET.top + ((top - v) / (top - low || 1)) * plotH;
  // The values of a curve that have a place on the plot
  const placed = (c: Curve, values: Curve['values']) =>
    values.map((v, i) => (radiusOf(c)[i] == null || (log && (v ?? 0) <= 0) ? null : v));
  const pointOf =
    (c: Curve) =>
    (value: number, i: number): [number, number] => [x(radiusOf(c)[i]!), y(value)];
  // (each curve read at the radius of its nearest point)
  const read =
    at === null
      ? []
      : curves
          .map((c) => ({ c, i: nearestIndex(radiusOf(c), at) }))
          .filter(
            ({ c, i }) =>
              i !== null && c.values[i] !== null && (!log || (c.values[i] as number) > 0),
          );
  return (
    <div className="gx-plot">
      <div className="gx-plot-area" ref={ref}>
        {empty ? (
          <Note className="gx-curves-empty">{emptyText}</Note>
        ) : (
          width > 0 &&
          height > 0 && (
            <svg
              width={width}
              height={height}
              onPointerMove={(event) => {
                const box = event.currentTarget.getBoundingClientRect();
                const r = ((event.clientX - box.left - INSET.left) / plotW) * rmax;
                setAt(r >= 0 && r <= rmax ? r : null);
              }}
              onPointerLeave={() => setAt(null)}
            >
              {unit && (
                <text
                  className="gx-tick"
                  x={unit.length < SHORT ? INSET.left - 6 : 0}
                  y={INSET.top - 8}
                  textAnchor={unit.length < SHORT ? 'end' : 'start'}
                >
                  {unit}
                </text>
              )}
              {yTicks.map((t) => (
                <g key={t}>
                  <line
                    className={t === 0 || (log && t === yTicks[0]) ? 'gx-axis' : 'gx-grid'}
                    x1={INSET.left}
                    x2={INSET.left + plotW}
                    y1={y(t)}
                    y2={y(t)}
                  />
                  <text className="gx-tick" x={INSET.left - 6} y={y(t) + 4} textAnchor="end">
                    {tickText(t, yTicks)}
                  </text>
                </g>
              ))}
              {ticks(0, rmax, Math.max(2, Math.floor(plotW / 70))).map((t) => (
                <text
                  key={t}
                  className="gx-tick"
                  x={x(t)}
                  y={INSET.top + plotH + 15}
                  textAnchor={x(t) > width - INSET.right - 12 ? 'end' : 'middle'}
                >
                  {readable(t, 3)}
                </text>
              ))}
              <text
                className="gx-tick"
                x={INSET.left + plotW / 2}
                y={INSET.top + plotH + 30}
                textAnchor="middle"
              >
                {across.unit ? `${across.name}, ${across.unit}` : across.name}
              </text>
              {rings?.map((r, i) =>
                r <= rmax ? (
                  <line
                    key={i}
                    className="gx-ring"
                    x1={x(r)}
                    x2={x(r)}
                    y1={INSET.top + plotH}
                    y2={INSET.top + plotH - 5}
                  />
                ) : null,
              )}
              {curves.map((c) =>
                c.band ? (
                  <path
                    key={`${c.name}-band`}
                    className="gx-band"
                    d={bandPath(placed(c, c.band.low), c.band.high, pointOf(c))}
                    style={{ fill: paintOf(c.colour) }}
                  />
                ) : null,
              )}
              {curves.map((c) => (
                <path
                  key={c.name}
                  d={linePath(placed(c, c.values), pointOf(c))}
                  fill="none"
                  stroke={paintOf(c.colour)}
                  strokeWidth={c.width ?? 1.8}
                  strokeDasharray={c.dash}
                  strokeLinejoin="round"
                />
              ))}
              {at !== null && (
                <g className="gx-cursor">
                  <line x1={x(at)} x2={x(at)} y1={INSET.top} y2={INSET.top + plotH} />
                  {read.map(({ c, i }) => (
                    <circle
                      key={c.name}
                      cx={x(radiusOf(c)[i!] as number)}
                      cy={y(c.values[i!] as number)}
                      r={3}
                      style={{ fill: paintOf(c.colour) }}
                    />
                  ))}
                </g>
              )}
            </svg>
          )
        )}
        {at !== null && read.length > 0 && (
          <div
            className="gx-curves-read"
            style={{ left: Math.min(width - 190, Math.max(0, x(at) + 10)) }}
          >
            <b>
              {readable(at, 3)}
              {across.unit}
            </b>
            {read.map(({ c, i }) => (
              <span key={c.name}>
                <i style={{ background: paintOf(c.colour) }} />
                {c.label}
                <em>{readable(c.values[i!] as number, 4)}</em>
              </span>
            ))}
            <small>{unit}</small>
          </div>
        )}
      </div>
      {!empty && (
        <div className="gx-key">
          {groups.map(([group, colour]) => (
            <span key={`g-${group}`}>
              <KeyLine colour={colour} />
              {group}
            </span>
          ))}
          {meanings.length > 0 &&
            meanings.map((c) => (
              <span key={`m-${c.meaning}`}>
                <KeyLine colour="muted" dash={c.dash} width={c.width} />
                {c.meaning}
              </span>
            ))}
          {loose.map((c) => (
            <span key={c.name}>
              <KeyLine colour={c.colour} dash={c.dash} width={c.width} />
              {c.label}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

// A line of the key: of a colour, dash and width
export function KeyLine({
  colour,
  dash,
  width,
}: {
  colour: string;
  dash?: string;
  width?: number;
}) {
  return (
    <svg viewBox="0 0 22 8" aria-hidden="true">
      <line
        x1="1"
        x2="21"
        y1="4"
        y2="4"
        stroke={paintOf(colour)}
        strokeWidth={Math.min(width ?? 1.8, 2.4)}
        strokeDasharray={dash}
      />
    </svg>
  );
}
