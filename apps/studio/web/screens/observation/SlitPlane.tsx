// The spectra along a slit in the picture of an observation (see
// ObservationPicture), drawn as the cuts of the page of a fit (see
// board/CutViews): the offset along the slit across, the velocity up. A
// click picks a position, whose spectrum shows under it; what is under
// the pointer shows in the bar at the foot of the page.
import { useElementSize } from '@mantine/hooks';
import { useState, type ReactNode } from 'react';
import type { SlitSpectra } from '@/entities/observation/slit';
import { readable } from '@/shared/lib/format';
import { edgesOf } from '@/shared/lib/series';
import { CutAxes } from '@/shared/map/CutAxes';
import { MapFigure } from '@/shared/map/MapFigure';
import { Crosshair, Marks } from '@/shared/map/Marks';
import { type Pixel } from '@/shared/map/pixels';
import type { Stretching } from '@/shared/map/stretch';
import { InPlace } from '@/shared/ui/slots';

export function SlitPlane({
  spectra,
  range,
  colours,
  about,
  picked,
  onPick,
}: {
  spectra: SlitSpectra | undefined;
  range: [number, number] | null;
  colours: Stretching;
  about: ReactNode;
  // The position picked, by its place along the slit
  picked: number | null;
  onPick: (position: number) => void;
}) {
  const { ref, width: side } = useElementSize();
  const [hover, setHover] = useState<Pixel | null>(null);
  const { values, positions = [0], velocities = [0], unit = '' } = spectra ?? {};
  const [n, nchannels] = [positions.length, velocities.length];
  const value = hover && values?.[hover[1] * n + hover[0]];
  return (
    <div ref={ref}>
      <MapFigure
        title="As observed"
        about={about}
        values={values}
        shape={[nchannels, n]}
        range={range}
        size={[side, side]}
        {...colours}
        onHover={setHover}
        onPick={([position]) => onPick(position)}
        label="The spectra along the slit"
        axes={
          spectra && (
            <CutAxes
              size={[side, side]}
              across={edgesOf(positions)}
              up={edgesOf(velocities)}
              unit="″"
              upUnit="km/s"
            />
          )
        }
      >
        <Marks>
          {picked !== null && (
            <rect className="ob-picked" x={picked} y={0} width={1} height={nchannels} />
          )}
          <Crosshair at={hover} />
        </Marks>
      </MapFigure>
      {hover && (
        <InPlace name="readout">
          {[
            `${readable(positions[hover[0]], 3)}″ along the slit`,
            `${readable(velocities[hover[1]], 4)} km/s`,
            Number.isFinite(value) && `${readable(value!, 4)}${unit ? ` ${unit}` : ''}`,
          ]
            .filter(Boolean)
            .join(' · ')}
        </InPlace>
      )}
    </div>
  );
}
