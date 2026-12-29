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
import type { PVDiagram } from '../../api/queries';
import { ColourBar, type Scale } from '../../components/ColourBar';
import { rampColour, rampStops, useColourMap, useScheme } from '../../components/colours';
import { readable, tickText, ticks } from '../../components/format';
import { unitText } from '../../components/units';
import { InPlace } from '../../components/ui/places';
import { lightOn } from './light';

const PAD = { left: 44, right: 14, top: 20, bottom: 34 };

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
  const colourMap = useColourMap();
  const scheme = useScheme();
  const [at, setAt] = useState<{ i: number; j: number } | null>(null);
  const npositions = pv.positions.length;
  const nchannels = pv.spectral.length;
  const step = pv.step ?? 1;
  const unit = pv.step === null ? 'px' : '″';
  const positions = pv.positions.map((p) => p * step);
  const [pLow, pHigh] = [positions[0] ?? 0, positions[npositions - 1] ?? 1];
  const [vLow, vHigh] = [Math.min(...pv.spectral), Math.max(...pv.spectral)];
  const plotW = Math.max(10, width - PAD.left - PAD.right);
  const plotH = Math.max(10, height - PAD.top - PAD.bottom);
  const x = (p: number) => PAD.left + ((p - pLow) / (pHigh - pLow || 1)) * plotW;
  const y = (v: number) => PAD.top + ((vHigh - v) / (vHigh - vLow || 1)) * plotH;
  const light = useMemo(
    () =>
      lightOn(
        scale,
        pv.values.reduce((peak, v) => (v > peak ? v : peak), 0),
      ),
    [pv, scale],
  );

  // (the diagram as a picture: a pixel for each position and channel, the
  // highest velocity at the top)
  useEffect(() => {
    const context = canvas.current?.getContext('2d');
    if (!context || npositions === 0 || nchannels === 0) return;
    const stops = rampStops(false);
    const [low, high] = light.range;
    const image = context.createImageData(npositions, nchannels);
    const rising = pv.spectral[nchannels - 1] >= pv.spectral[0];
    for (let c = 0; c < nchannels; c++) {
      const row = rising ? nchannels - 1 - c : c;
      for (let i = 0; i < npositions; i++) {
        const v = pv.values[c * npositions + i];
        const drawn = light.on(v);
        const [r, g, b] = rampColour(
          stops,
          Number.isFinite(drawn) ? (drawn - low) / (high - low) : 0,
        );
        image.data.set([r, g, b, Number.isFinite(v) ? 255 : 0], (row * npositions + i) * 4);
      }
    }
    context.putImageData(image, 0, 0);
  }, [pv, light, npositions, nchannels, colourMap, scheme]);

  const modelPath = model
    ?.filter((m) => m.position >= pLow && m.position <= pHigh && Number.isFinite(m.velocity))
    .map(
      (m, k) =>
        `${k ? 'L' : 'M'}${x(m.position).toFixed(1)},${y(Math.min(vHigh, Math.max(vLow, m.velocity))).toFixed(1)}`,
    )
    .join('');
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
          className="gx-pv"
          width={npositions}
          height={nchannels}
          style={{ left: PAD.left, top: PAD.top, width: plotW, height: plotH }}
        />
        {width > 0 && height > 0 && (
          <svg
            className="gx-pv-over"
            width={width}
            height={height}
            onPointerMove={(event) => {
              const box = event.currentTarget.getBoundingClientRect();
              const fx = (event.clientX - box.left - PAD.left) / plotW;
              const fy = (event.clientY - box.top - PAD.top) / plotH;
              if (fx < 0 || fx > 1 || fy < 0 || fy > 1) return setAt(null);
              const i = Math.min(npositions - 1, Math.round(fx * (npositions - 1)));
              const v = vHigh - fy * (vHigh - vLow);
              let j = 0;
              for (let c = 1; c < nchannels; c++)
                if (Math.abs(pv.spectral[c] - v) < Math.abs(pv.spectral[j] - v)) j = c;
              setAt({ i, j });
            }}
            onPointerLeave={() => setAt(null)}
          >
            <text className="gx-tick" x={0} y={PAD.top - 8}>
              {unitText(pv.unit)}
            </text>
            {ticks(vLow, vHigh, 4).map((t, _, all) => (
              <text
                key={`v${t}`}
                className="gx-tick"
                x={PAD.left - 6}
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
                y={PAD.top + plotH + 15}
                textAnchor="middle"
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
              along the axis, {unit}
            </text>
            {modelPath && <path className="gx-pv-model" d={modelPath} />}
          </svg>
        )}
      </div>
      <div style={{ padding: `0 ${PAD.right}px 0 ${PAD.left}px` }}>
        <ColourBar range={light.bar} scale={scale} diverging={false} unit="" />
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
