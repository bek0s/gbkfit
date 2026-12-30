import { useElementSize } from '@mantine/hooks';
import { useMemo, useState } from 'react';
import type { PsfDrawing } from '@/entities/response/queries';
import { widthAt, type Width } from '@/shared/lib/contour';
import { readable } from '@/shared/lib/format';
import { ColourBar } from '@/shared/map/ColourBar';
import { MapView } from '@/shared/map/MapView';
import { Contour, Marks, PixelMark } from '@/shared/map/Marks';
import type { Pixel } from '@/shared/map/pixels';
import { useStretch } from '@/shared/map/stretch';
import { CutPlot, type CutKind } from '@/shared/plot/CutPlot';
import { useEscape } from '@/shared/ui/hooks/keys';
import { InSlot } from '@/shared/ui/slots';
import { pixelOffsetText, offsetTicks, psfMapOf, type PsfMap } from './psfMap';
import styles from './PsfPlot.module.css';
import { fractionText, SCALES, scaled, type ResponseScale } from './scale';

// The room about the map (px): of the cuts at its sides, at least and at most, of
// the gap between them, and of what is under it, the numbers of its offsets and
// its colour bar
const CUTS = [52, 104];
const GAP = 9;
const UNDER = 50;

interface Cut {
  through: Pixel;
  kind: CutKind;
}

// The map of a PSF, as large as its place allows, with its cuts along x, over it,
// and along y, at its side: through its peak, through the pixel clicked, which
// stays, and through the one under the pointer
export function PsfPlot({ psf, scale }: { psf: PsfDrawing; scale: ResponseScale }) {
  const map = useMemo(() => psfMapOf(psf, scale), [psf, scale]);
  const { limits, numbers, half } = SCALES[scale];
  const {
    peak,
    rows,
    shown: [x0, x1, y0, y1],
    centre: [cx, cy],
    step: [dx, dy],
  } = map;
  const place = useElementSize();
  const [width, height, cut] = sizesOf(map, place);
  const stretching = useStretch('psf');

  const [hover, setHover] = useState<Pixel | null>(null);
  const [pinned, pin] = usePinned(map);
  const pointed = hover !== null && isWithin(hover, map) ? hover : null;
  const read = pointed ?? pinned;
  const kept: Cut[] = [
    ...(pinned ? [{ through: pinned, kind: 'pinned' as const }] : []),
    ...(pointed ? [{ through: pointed, kind: 'hover' as const }] : []),
  ];
  const cuts: Cut[] = [{ through: [cx, cy], kind: 'peak' }, ...kept];
  const rowOf = (j: number) => rows[j] ?? [];
  const columnOf = (i: number) => rows.map((row) => row[i]);
  // The FWHM of a cut through the peak
  const widthOf = (values: number[]): Width | null => {
    const at = widthAt(values, peak / 2);
    return at && { level: half, from: at[0], to: at[1] };
  };
  const cutPlot = { limits, numbers };
  return (
    <div className={styles.place} ref={place.ref}>
      {width > 0 && height > 0 && (
        <div
          className={styles.grid}
          style={{
            gridTemplateColumns: `${width}px ${cut}px`,
            gridTemplateRows: `${cut}px ${height}px`,
          }}
        >
          <CutPlot
            {...cutPlot}
            lines={cuts.map(({ through: [, j], kind }) => ({
              values: scaled(rowOf(j), peak, scale),
              kind,
            }))}
            shown={[x0, x1]}
            size={[width, cut]}
            marks={kept.map(({ through: [at], kind }) => ({ at, kind }))}
            level={widthOf(rowOf(cy))}
            label="The cuts along x"
          />
          <div
            className={styles.map}
            title="A click keeps the cuts through a pixel; another, or Esc, lets it go"
          >
            <MapView
              values={map.values}
              shape={map.shape}
              range={limits}
              shown={map.shape[1] > 1 ? map.shown : undefined}
              {...stretching}
              onHover={setHover}
              onPick={pin}
              label="The PSF"
            >
              <Marks>
                {map.half && <Contour path={map.half} />}
                {pinned && <PixelMark at={pinned} />}
              </Marks>
            </MapView>
            {map.half && (
              <span
                className={styles.key}
                title="The contour at half the peak, and the widths at half the peak of the cuts through it"
              >
                <i />
                FWHM
              </span>
            )}
            {offsetTicks([x0, x1], cx, dx, width).map(({ offset, at }) => (
              <span key={offset} className={styles.x} style={{ left: `${at * 100}%` }}>
                {readable(offset, 3)}″
              </span>
            ))}
            {offsetTicks([y0, y1], cy, dy, height).map(({ offset, at }) => (
              <span key={offset} className={styles.y} style={{ bottom: `${at * 100}%` }}>
                {readable(offset, 3)}″
              </span>
            ))}
          </div>
          <CutPlot
            {...cutPlot}
            lines={cuts.map(({ through: [i], kind }) => ({
              values: scaled(columnOf(i), peak, scale),
              kind,
            }))}
            shown={[y0, y1]}
            size={[cut, height]}
            marks={kept.map(({ through: [, at], kind }) => ({ at, kind }))}
            level={widthOf(columnOf(cx))}
            isVertical
            label="The cuts along y"
          />
          <div className={styles.bar}>
            <ColourBar range={limits} unit="" {...stretching} />
          </div>
        </div>
      )}
      {read !== null && (
        <InSlot name="readout">
          x {pixelOffsetText(read[0], cx, dx)} · y {pixelOffsetText(read[1], cy, dy)} ·{' '}
          {fractionText(rowOf(read[1])[read[0]] ?? 0, peak, scale)}
        </InSlot>
      )}
    </div>
  );
}

const isWithin = ([x, y]: Pixel, { shape: [ny, nx] }: PsfMap) => x < nx && y < ny;

// The width and the height of the map, as the part of the sky it shows is and as
// large as its place leaves it, and the depth of the cuts (px)
function sizesOf(
  { shown: [x0, x1, y0, y1], step }: PsfMap,
  place: { width: number; height: number },
): [width: number, height: number, cut: number] {
  const [dx, dy] = step.map(Math.abs);
  const sky = [(x1 - x0 + 1) * dx, (y1 - y0 + 1) * dy];
  const cut = Math.round(Math.min(CUTS[1], Math.max(CUTS[0], 0.16 * place.height)));
  const perArcsec = Math.max(
    0,
    Math.min((place.width - cut - GAP) / sky[0], (place.height - cut - GAP - UNDER) / sky[1]),
  );
  return [Math.floor(sky[0] * perArcsec), Math.floor(sky[1] * perArcsec), cut];
}

// The pixel that the cuts are kept through, null for none, and what a click on a
// pixel does: keeps it, or lets it go. It is remembered as its offset from the
// centre (arcsec), so that it stays there on other pixels.
function usePinned({ shape: [ny, nx], centre: [cx, cy], step }: PsfMap) {
  const [offset, setOffset] = useState<[x: number, y: number] | null>(null);
  useEscape(offset && (() => setOffset(null)));
  const [dx, dy] = step.map(Math.abs);
  const nearest = (at: number, count: number) => Math.min(count - 1, Math.max(0, Math.round(at)));
  const pinned: Pixel | null = offset && [
    nearest(cx + offset[0] / dx, nx),
    nearest(cy + offset[1] / dy, ny),
  ];
  const pick = ([x, y]: Pixel) =>
    setOffset(pinned && pinned[0] === x && pinned[1] === y ? null : [(x - cx) * dx, (y - cy) * dy]);
  return [pinned, pick] as const;
}
