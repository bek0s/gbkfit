// A position-velocity diagram of a galaxy (see the server's /views/pv): the
// light of its cube along a slit through its centre, at each position
// (arcsec along the slit, positive towards its position angle: its
// receding side) and velocity, on the scale of the light of all the views,
// in the colours of the colour map, its colour bar under it; over it, the
// line of sight velocity of the rotation of its main component along its
// major axis (vsys + v(R) sin i, of the sign of the side), if given. What
// the pointer is over shows in the bar at the foot of the page.
import { useElementSize } from '@mantine/hooks';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { PVDiagram } from '@/shared/api/queries';
import { useRamp } from '@/shared/design/ramp';
import { readable } from '@/shared/lib/format';
import { nearestIndex } from '@/shared/lib/series';
import { unitText } from '@/shared/lib/units';
import { ColourBar } from '@/shared/map/ColourBar';
import { paintRaster } from '@/shared/map/paint';
import type { Scale } from '@/shared/map/scale';
import { INSET } from '@/shared/plot/frame';
import { pathThrough } from '@/shared/plot/path';
import { ticks, tickText } from '@/shared/plot/ticks';
import { InPlace } from '@/shared/ui/slots';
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
  const canvas = useRef<HTMLCanvasElement>(null);
  const ramp = useRamp();
  const [at, setAt] = useState<{ i: number; j: number } | null>(null);
  const npositions = pv.positions.length;
  const nchannels = pv.spectral.length;
  const step = pv.step ?? 1;
  const unit = pv.step === null ? 'px' : '″';
  const positions = pv.positions.map((p) => p * step);
  const [pLow, pHigh] = [positions[0] ?? 0, positions[npositions - 1] ?? 1];
  const [vLow, vHigh] = [Math.min(...pv.spectral), Math.max(...pv.spectral)];
  const plotW = Math.max(10, width - INSET.left - INSET.right);
  const plotH = Math.max(10, height - INSET.top - INSET.bottom);
  const x = (p: number) => INSET.left + ((p - pLow) / (pHigh - pLow || 1)) * plotW;
  const y = (v: number) => INSET.top + ((vHigh - v) / (vHigh - vLow || 1)) * plotH;
  const light = useMemo(
    () =>
      lightOn(
        scale,
        pv.values.reduce((peak, v) => (v > peak ? v : peak), 0),
      ),
    [pv, scale],
  );

  // The diagram with its highest velocity at the top, a pixel without light
  // in the lowest colour, and one without a value clear
  useEffect(() => {
    const rising = pv.spectral[nchannels - 1] >= pv.spectral[0];
    const drawn = new Float32Array(npositions * nchannels);
    for (let c = 0; c < nchannels; c++)
      for (let i = 0; i < npositions; i++) {
        const value = pv.values[c * npositions + i];
        const lit = light.on(value);
        drawn[(rising ? c : nchannels - 1 - c) * npositions + i] =
          Number.isFinite(value) && !Number.isFinite(lit) ? light.range[0] : lit;
      }
    const raster = { values: drawn, nx: npositions, ny: nchannels };
    paintRaster(canvas.current!, raster, { ramp, range: light.range });
  }, [pv, light, npositions, nchannels, ramp]);

  const modelPath =
    model &&
    pathThrough(
      model
        .filter((m) => m.position >= pLow && m.position <= pHigh && Number.isFinite(m.velocity))
        .map((m) => [x(m.position), y(Math.min(vHigh, Math.max(vLow, m.velocity)))] as const),
    );
  const read = at && {
    position: positions[at.i],
    velocity: pv.spectral[at.j],
    value: pv.values[at.j * npositions + at.i],
  };
  return (
    <div className="gx-plot">
      <div className="gx-plot-area" ref={ref}>
        {/* (always there, so that it is drawn as the diagram comes) */}
        <canvas
          ref={canvas}
          data-drawing
          className="gx-pv"
          style={{ left: INSET.left, top: INSET.top, width: plotW, height: plotH }}
        />
        {width > 0 && height > 0 && (
          <svg
            className="gx-pv-over"
            width={width}
            height={height}
            onPointerMove={(event) => {
              const box = event.currentTarget.getBoundingClientRect();
              const fx = (event.clientX - box.left - INSET.left) / plotW;
              const fy = (event.clientY - box.top - INSET.top) / plotH;
              if (fx < 0 || fx > 1 || fy < 0 || fy > 1) return setAt(null);
              const i = Math.min(npositions - 1, Math.round(fx * (npositions - 1)));
              const v = vHigh - fy * (vHigh - vLow);
              setAt({ i, j: nearestIndex(pv.spectral, v) ?? 0 });
            }}
            onPointerLeave={() => setAt(null)}
          >
            <text className="gx-tick" x={0} y={INSET.top - 8}>
              {unitText(pv.unit)}
            </text>
            {ticks(vLow, vHigh, 4).map((t, _, all) => (
              <text
                key={`v${t}`}
                className="gx-tick"
                x={INSET.left - 6}
                y={y(t) + 4}
                textAnchor="end"
              >
                {tickText(t, all)}
              </text>
            ))}
            {ticks(pLow, pHigh, Math.max(2, Math.floor(plotW / 70))).map((t) => (
              <text
                key={`p${t}`}
                className="gx-tick"
                x={x(t)}
                y={INSET.top + plotH + 15}
                textAnchor="middle"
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
              along the axis, {unit}
            </text>
            {modelPath && <path className="gx-pv-model" d={modelPath} />}
          </svg>
        )}
      </div>
      <div style={{ padding: `0 ${INSET.right}px 0 ${INSET.left}px` }}>
        <ColourBar range={light.bar} scale={scale} unit="" />
      </div>
      {read && (
        <InPlace name="readout">
          {readable(read.position, 3)}
          {unit} · {readable(read.velocity, 4)} {unitText(pv.unit)} ·{' '}
          {Number.isFinite(read.value) ? readable(read.value, 3) : 'no value'}
        </InPlace>
      )}
    </div>
  );
}
