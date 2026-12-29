// Curves along a radius on one plot that fills its place, with the unit of their
// values over their axis, the rings of a component marked on that of the radii, a
// key under the plot, and what every curve is at the radius under the pointer.
import { useElementSize } from '@mantine/hooks';
import { useState } from 'react';
import { readable } from '@/shared/lib/format';
import { extentOf, isKnown, nearestIndex } from '@/shared/lib/series';
import { Dot } from '@/shared/ui/text/Dot';
import { Empty } from '@/shared/ui/state/Empty';
import { AxisText, BottomAxis, ValueAxis } from './Axes';
import styles from './CurvePlot.module.css';
import { cssOf, scaleOf, type Curve } from './curves';
import { INSET } from './frame';
import { bandPath, linePath } from './path';
import { PlotKey, type KeyEntry } from './PlotKey';
import { ticks } from './ticks';

// A unit of fewer characters ends where the numbers under it do
const SHORT = 7;

const RADIUS = { name: 'radius', unit: '″' };

// The least room of a number across (px), and the width of the readout
const ACROSS = 70;
const READOUT = 190;

export function CurvePlot({
  curves,
  radius,
  rings = [],
  unit,
  empty,
  isLog = false,
  across = RADIUS,
}: {
  curves: Curve[];
  // The radii of the curves (arcsec), and those of the rings to mark
  radius: (number | null)[];
  rings?: number[] | null;
  unit: string;
  // What shows without curves
  empty: string;
  // Whether the values are on a logarithmic axis
  isLog?: boolean;
  // What the radii are, if they are not radii
  across?: { name: string; unit: string };
}) {
  const { ref, width: boxWidth, height: boxHeight } = useElementSize();
  // The radius under the pointer
  const [at, setAt] = useState<number | null>(null);
  const radiusOf = (curve: Curve) => curve.radius ?? radius;
  const farthest = extentOf(curves.flatMap(radiusOf))?.[1] ?? 0;
  const scale = farthest > 0 ? scaleOf(curves, isLog) : null;
  const width = Math.max(10, boxWidth - INSET.left - INSET.right);
  const height = Math.max(10, boxHeight - INSET.top - INSET.bottom);
  const X = (r: number) => (r / farthest) * width;
  const Y = (value: number) => (1 - (scale?.at(value) ?? 0)) * height;
  // The values of a curve that have a place on the plot
  const placed = (curve: Curve, values: Curve['values']) =>
    values.map((value, i) =>
      isKnown(radiusOf(curve)[i]) && scale?.at(value) != null ? value : null,
    );
  const pointOf =
    (curve: Curve) =>
    (value: number, i: number): [number, number] => [X(radiusOf(curve)[i]!), Y(value)];
  // Each curve at the nearest of its points
  const read = curves.flatMap((curve) => {
    const i = at === null ? null : nearestIndex(radiusOf(curve), at);
    const value = i === null ? null : placed(curve, curve.values)[i];
    return isKnown(value) ? [{ curve, r: radiusOf(curve)[i!]!, value }] : [];
  });
  return (
    <div className={styles.plot}>
      <div className={styles.area} ref={ref}>
        {scale === null ? (
          <Empty>{empty}</Empty>
        ) : (
          boxWidth > 0 &&
          boxHeight > 0 && (
            <svg
              width={boxWidth}
              height={boxHeight}
              data-drawing
              onPointerMove={(event) => {
                const { left } = event.currentTarget.getBoundingClientRect();
                const r = ((event.clientX - left - INSET.left) / width) * farthest;
                setAt(r >= 0 && r <= farthest ? r : null);
              }}
              onPointerLeave={() => setAt(null)}
            >
              <g transform={`translate(${INSET.left} ${INSET.top})`}>
                {unit && (
                  <AxisText
                    x={unit.length < SHORT ? -6 : -INSET.left}
                    y={-8}
                    textAnchor={unit.length < SHORT ? 'end' : 'start'}
                  >
                    {unit}
                  </AxisText>
                )}
                <ValueAxis
                  ticks={scale.ticks}
                  yOf={Y}
                  width={width}
                  strong={isLog ? scale.ticks[0] : 0}
                />
                <BottomAxis
                  ticks={ticks(0, farthest, Math.max(2, Math.floor(width / ACROSS)))}
                  xOf={X}
                  size={[width, height]}
                  textOf={(r) => readable(r, 3)}
                  title={[across.name, across.unit].filter(Boolean).join(', ')}
                  keepsIn="end"
                />
                {rings
                  ?.filter((r) => r <= farthest)
                  .map((r, i) => (
                    <line
                      key={i}
                      className={styles.ring}
                      x1={X(r)}
                      x2={X(r)}
                      y1={height}
                      y2={height - 5}
                    />
                  ))}
                {curves.map(
                  (curve) =>
                    curve.band && (
                      <path
                        key={curve.name}
                        className={styles.band}
                        style={{ fill: cssOf(curve.colour) }}
                        d={bandPath(placed(curve, curve.band.low), curve.band.high, pointOf(curve))}
                      />
                    ),
                )}
                {curves.map((curve) => (
                  <path
                    key={curve.name}
                    d={linePath(placed(curve, curve.values), pointOf(curve))}
                    fill="none"
                    stroke={cssOf(curve.colour)}
                    strokeWidth={curve.width ?? 1.8}
                    strokeDasharray={curve.dash}
                    strokeLinejoin="round"
                  />
                ))}
                {at !== null && (
                  <g className={styles.cursor}>
                    <line x1={X(at)} x2={X(at)} y2={height} />
                    {read.map(({ curve, r, value }) => (
                      <circle
                        key={curve.name}
                        cx={X(r)}
                        cy={Y(value)}
                        r={3}
                        style={{ fill: cssOf(curve.colour) }}
                      />
                    ))}
                  </g>
                )}
              </g>
            </svg>
          )
        )}
        {at !== null && read.length > 0 && (
          <div
            className={styles.readout}
            style={{
              left: Math.min(boxWidth - READOUT, Math.max(0, INSET.left + X(at) + 10)),
            }}
          >
            <b>
              {readable(at, 3)}
              {across.unit}
            </b>
            {read.map(({ curve, value }) => (
              <span key={curve.name}>
                <Dot colour={cssOf(curve.colour)} />
                {curve.label}
                <em>{readable(value, 4)}</em>
              </span>
            ))}
            <small>{unit}</small>
          </div>
        )}
      </div>
      {scale !== null && (
        <div className={styles.key}>
          <PlotKey entries={entriesOf(curves)} />
        </div>
      )}
    </div>
  );
}

// The key of curves: of those of components, the colour of each component, and
// apart, what their dashes mean; of the others, each
function entriesOf(curves: Curve[]): KeyEntry[] {
  const grouped = curves.filter(({ group }) => group !== undefined);
  const groups = new Map(grouped.map(({ group, colour }) => [group!, colour]));
  const meant = grouped.filter(({ meaning }) => meaning !== undefined);
  const meanings = new Map(meant.map((curve) => [curve.meaning!, curve]));
  return [
    ...[...groups].map(([label, colour]) => ({ label, colour })),
    ...[...meanings].map(([label, { dash, width }]) => ({ label, colour: 'muted', dash, width })),
    ...curves
      .filter(({ group }) => group === undefined)
      .map(({ label, colour, dash, width }) => ({ label, colour, dash, width })),
  ];
}
