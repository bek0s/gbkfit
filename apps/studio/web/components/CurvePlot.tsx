// Curves of a galaxy along its radius (see the server's /views/galaxy),
// drawn on one plot that fills its place: each its label, colour and dash,
// the unit over the axis of values, a key under the plot (of curves of
// components, their colours and, apart, what their dashes mean; of others,
// each), and a readout of every curve at the radius under the pointer; the
// rings of a component marked on the axis of radii. What the curves are is
// up to the views (see Profiles): the speeds, dispersions and densities of
// the components, their orientation along their rings, the circular speeds
// of the mass.
import { useElementSize } from '@mantine/hooks';
import { useState } from 'react';
import type { GalaxyRender } from '../api/queries';
import { readable, tickText, ticks } from './format';

const PAD = { left: 44, right: 14, top: 20, bottom: 34 };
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

// The circular speeds of the mass of a render: in all (and in Newtonian
// gravity, if it differs), of each mass component (in its colour: see
// massColours), with the rotation of its components over them (each in
// the colour of its component)
export function massCurves(
  render: Pick<GalaxyRender, 'curves'>,
  colours: Map<string, string>,
  massColours: Map<string, string>,
): Curve[] {
  const curves: Curve[] = [];
  const names = Object.keys(render.curves);
  const own = (name: string, family: string) =>
    name === family ? '' : name.slice(family.length + 1);
  const masses = names.filter((n) => n.startsWith('vcirc_'));
  // (of one mass component, its curve is that of all)
  for (const name of masses.length > 1 ? masses : []) {
    curves.push({
      name,
      label: own(name, 'vcirc'),
      colour: massColours.get(own(name, 'vcirc')) ?? 'muted',
      values: render.curves[name],
      dash: '5 4',
    });
  }
  if (render.curves.vnewton && differs(render.curves.vnewton, render.curves.vcirc)) {
    curves.push({
      name: 'vnewton',
      label: 'Newtonian',
      colour: 'muted',
      values: render.curves.vnewton,
      dash: '2 3',
    });
  }
  if (render.curves.vcirc)
    curves.push({
      name: 'vcirc',
      label: 'circular speed',
      colour: 'fg',
      values: render.curves.vcirc,
      width: 2.4,
    });
  // (of the components that rotate: not e.g. a cone that flows out only)
  for (const name of names.filter(
    (n) =>
      (n === 'rotation' || n.startsWith('rotation_')) &&
      render.curves[n].some((v) => v !== null && v !== 0),
  )) {
    const component = own(name, 'rotation');
    curves.push({
      name,
      label: `rotation of ${component || 'the component'}`,
      colour: colours.get(component) ?? 'fg2',
      values: render.curves[name],
      width: 1.4,
    });
  }
  return curves;
}

function differs(a: (number | null)[], b: (number | null)[] | undefined): boolean {
  if (!b) return true;
  return a.some(
    (v, i) =>
      v !== null &&
      b[i] !== null &&
      Math.abs(v - (b[i] as number)) > 1e-6 * Math.max(1, Math.abs(v)),
  );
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
  const plotW = Math.max(10, width - PAD.left - PAD.right);
  const plotH = Math.max(10, height - PAD.top - PAD.bottom);
  const x = (r: number) => PAD.left + (r / (rmax || 1)) * plotW;
  const y = log
    ? (v: number) =>
        PAD.top +
        ((decades[1] - Math.log10(Math.max(v, 10 ** decades[0]))) / (decades[1] - decades[0])) *
          plotH
    : (v: number) => PAD.top + ((top - v) / (top - low || 1)) * plotH;
  const path = (c: Curve) => {
    const radii = radiusOf(c);
    let d = '';
    let pen = false;
    c.values.forEach((v, i) => {
      const r = radii[i];
      if (v === null || r === null || r === undefined || !Number.isFinite(v) || (log && v <= 0)) {
        pen = false;
        return;
      }
      d += `${pen ? 'L' : 'M'}${x(r).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  };
  // (a band: its high values out, its low values back, of the radii where
  // it has both)
  const bandPath = (c: Curve, band: NonNullable<Curve['band']>) => {
    const radii = radiusOf(c);
    const kept = radii
      .map((r, i) => [r, band.low[i], band.high[i]] as const)
      .filter(
        ([r, low, high]) =>
          r !== null &&
          low !== null &&
          high !== null &&
          Number.isFinite(low) &&
          Number.isFinite(high) &&
          (!log || low > 0),
      );
    if (kept.length < 2) return '';
    const out = kept.map(([r, , high]) => `${x(r!).toFixed(1)},${y(high!).toFixed(1)}`);
    const back = kept.map(([r, low]) => `${x(r!).toFixed(1)},${y(low!).toFixed(1)}`).reverse();
    return `M${[...out, ...back].join('L')}Z`;
  };
  // (each curve read at the radius of its nearest point)
  const read =
    at === null
      ? []
      : curves
          .map((c) => ({ c, i: nearest(radiusOf(c), at) }))
          .filter(
            ({ c, i }) =>
              i !== null && c.values[i] !== null && (!log || (c.values[i] as number) > 0),
          );
  return (
    <div className="gx-plot">
      <div className="gx-plot-area" ref={ref}>
        {empty ? (
          <p className="note gx-curves-empty">{emptyText}</p>
        ) : (
          width > 0 &&
          height > 0 && (
            <svg
              width={width}
              height={height}
              onPointerMove={(event) => {
                const box = event.currentTarget.getBoundingClientRect();
                const r = ((event.clientX - box.left - PAD.left) / plotW) * rmax;
                setAt(r >= 0 && r <= rmax ? r : null);
              }}
              onPointerLeave={() => setAt(null)}
            >
              {unit && (
                <text
                  className="gx-tick"
                  x={unit.length < SHORT ? PAD.left - 6 : 0}
                  y={PAD.top - 8}
                  textAnchor={unit.length < SHORT ? 'end' : 'start'}
                >
                  {unit}
                </text>
              )}
              {yTicks.map((t) => (
                <g key={t}>
                  <line
                    className={t === 0 || (log && t === yTicks[0]) ? 'gx-axis' : 'gx-grid'}
                    x1={PAD.left}
                    x2={PAD.left + plotW}
                    y1={y(t)}
                    y2={y(t)}
                  />
                  <text className="gx-tick" x={PAD.left - 6} y={y(t) + 4} textAnchor="end">
                    {tickText(t, yTicks)}
                  </text>
                </g>
              ))}
              {ticks(0, rmax, Math.max(2, Math.floor(plotW / 70))).map((t) => (
                <text
                  key={t}
                  className="gx-tick"
                  x={x(t)}
                  y={PAD.top + plotH + 15}
                  textAnchor={x(t) > width - PAD.right - 12 ? 'end' : 'middle'}
                >
                  {readable(t, 3)}
                </text>
              ))}
              <text
                className="gx-tick"
                x={PAD.left + plotW / 2}
                y={PAD.top + plotH + 30}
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
                    y1={PAD.top + plotH}
                    y2={PAD.top + plotH - 5}
                  />
                ) : null,
              )}
              {curves.map((c) =>
                c.band ? (
                  <path
                    key={`${c.name}-band`}
                    className="gx-band"
                    d={bandPath(c, c.band)}
                    style={{ fill: paintOf(c.colour) }}
                  />
                ) : null,
              )}
              {curves.map((c) => (
                <path
                  key={c.name}
                  d={path(c)}
                  fill="none"
                  stroke={paintOf(c.colour)}
                  strokeWidth={c.width ?? 1.8}
                  strokeDasharray={c.dash}
                  strokeLinejoin="round"
                />
              ))}
              {at !== null && (
                <g className="gx-cursor">
                  <line x1={x(at)} x2={x(at)} y1={PAD.top} y2={PAD.top + plotH} />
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

function nearest(radius: (number | null)[], r: number): number | null {
  let best: number | null = null;
  for (let i = 0; i < radius.length; i++) {
    const v = radius[i];
    if (v === null) continue;
    if (best === null || Math.abs(v - r) < Math.abs((radius[best] as number) - r)) best = i;
  }
  return best;
}
