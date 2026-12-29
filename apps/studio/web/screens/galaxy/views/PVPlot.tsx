// A position-velocity diagram of a galaxy (see the server's PVView): the
// light of its cube along a slit through its centre, at each position
// (arcsec along the slit, positive towards its position angle: its
// receding side) and velocity, on the scale of the light of all the views,
// in the colours of the colour map, its colour bar under it; over it, the
// line of sight velocity of the rotation of its main component along its
// major axis (vsys + v(R) sin i, of the sign of the side), if given. What
// the pointer is over shows in the bar at the foot of the page.
import { useElementSize } from '@mantine/hooks';
import { useMemo, useState } from 'react';
import type { PVDiagram } from '@/entities/evaluation/views';
import { readable } from '@/shared/lib/format';
import { within } from '@/shared/lib/numbers';
import { edgesOf } from '@/shared/lib/series';
import { unitText } from '@/shared/lib/units';
import { ColourBar } from '@/shared/map/ColourBar';
import { MapView } from '@/shared/map/MapView';
import type { Pixel } from '@/shared/map/pixels';
import type { Scale } from '@/shared/map/scale';
import { AxisText, BottomAxis, ValueAxis } from '@/shared/plot/Axes';
import { INSET } from '@/shared/plot/frame';
import { pathThrough } from '@/shared/plot/path';
import { ticks } from '@/shared/plot/ticks';
import { InPlace } from '@/shared/ui/slots';
import styles from './PVPlot.module.css';
import { lightOn } from './light';

export function PVPlot({
  pv,
  model,
  scale,
}: {
  pv: PVDiagram;
  model: { position: number; velocity: number }[] | null;
  scale: Scale;
}) {
  const { ref, width, height } = useElementSize();
  const [at, setAt] = useState<Pixel | null>(null);
  const [nx, ny] = [pv.positions.length, pv.spectral.length];
  const step = pv.step ?? 1;
  const unit = pv.step === null ? 'px' : '″';
  const plotW = Math.max(10, width - INSET.left - INSET.right);
  const plotH = Math.max(10, height - INSET.top - INSET.bottom);
  const light = useMemo(
    () =>
      lightOn(
        scale,
        pv.values.reduce((peak, v) => (v > peak ? v : peak), 0),
      ),
    [pv, scale],
  );
  // The rows with the highest velocity at the top, and a pixel without light in the lowest
  // colour
  const isRising = pv.spectral[ny - 1] >= pv.spectral[0];
  const channelAt = (row: number) => (isRising ? row : ny - 1 - row);
  const drawn = useMemo(
    () =>
      pv.values.map((_, k) => {
        const row = Math.floor(k / nx);
        const value = pv.values[(isRising ? row : ny - 1 - row) * nx + (k % nx)];
        const lit = light.on(value);
        return Number.isFinite(value) && !Number.isFinite(lit) ? light.range[0] : lit;
      }),
    [pv, light, nx, ny, isRising],
  );

  // The values at the outer edges of the pixels, and the places of others between them, as
  // fractions from the left and from the top
  const [pLow, pHigh] = edgesOf(pv.positions, step);
  const [vLow, vHigh] = edgesOf(pv.spectral).toSorted((a, b) => a - b);
  const xOf = (position: number) => (position - pLow) / (pHigh - pLow);
  const yOf = (velocity: number) => (vHigh - velocity) / (vHigh - vLow);
  const modelPath =
    model &&
    pathThrough(
      model
        .filter((m) => m.position >= pLow && m.position <= pHigh && Number.isFinite(m.velocity))
        .map(
          (m) => [xOf(m.position) * plotW, yOf(within(m.velocity, vLow, vHigh)) * plotH] as const,
        ),
    );
  const value = at && pv.values[channelAt(at[1]) * nx + at[0]];
  return (
    <div className={styles.plot}>
      <div className={styles.area} ref={ref}>
        <div
          className={styles.diagram}
          style={{ left: INSET.left, top: INSET.top, width: plotW, height: plotH }}
        >
          <MapView
            values={drawn}
            shape={[ny, nx]}
            range={light.range}
            onHover={setAt}
            label="Position and velocity"
          >
            {modelPath && (
              <svg className={styles.model} width={plotW} height={plotH} data-drawing>
                <path d={modelPath} />
              </svg>
            )}
          </MapView>
        </div>
        {width > 0 && height > 0 && (
          <svg className={styles.axes} data-drawing width={width} height={height}>
            <g transform={`translate(${INSET.left} ${INSET.top})`}>
              <AxisText x={-INSET.left} y={-8}>
                {unitText(pv.unit)}
              </AxisText>
              <ValueAxis
                ticks={ticks(vLow, vHigh, 4)}
                yOf={(v) => yOf(v) * plotH}
                width={plotW}
                hasLines={false}
              />
              <BottomAxis
                ticks={ticks(pLow, pHigh, Math.max(2, Math.floor(plotW / 70)))}
                xOf={(p) => xOf(p) * plotW}
                size={[plotW, plotH]}
                textOf={(p) => readable(p, 3)}
                title={`along the axis, ${unit}`}
                keepsIn="none"
              />
            </g>
          </svg>
        )}
      </div>
      <div style={{ padding: `0 ${INSET.right}px 0 ${INSET.left}px` }}>
        <ColourBar range={light.bar} scale={scale} unit="" />
      </div>
      {at && (
        <InPlace name="readout">
          {readable(pv.positions[at[0]] * step, 3)}
          {unit} · {readable(pv.spectral[channelAt(at[1])], 4)} {unitText(pv.unit)} ·{' '}
          {Number.isFinite(value) ? readable(value!, 3) : 'no value'}
        </InPlace>
      )}
    </div>
  );
}
