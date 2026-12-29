// The spectra along a slit in the picture of an observation (see Picture),
// drawn as the cuts of the page of a fit (see board/CutViews): the offset
// along the slit across, the velocity up. A click picks a position, whose
// spectrum shows under it; what is under the pointer shows in the bar at
// the foot of the page.
import { useElementSize } from '@mantine/hooks';
import { useState, type ReactNode } from 'react';
import { readable } from '../../components/format';
import { InPlace } from '../../components/ui/places';
import { edgesOf, type Pixel } from '../board/model';
import { BoardMap, CutAxes, type useBoardColours } from '../board/parts';

// The spectra along a slit: a row of the positions (arcsec along it) for
// each channel (km/s)
export interface SlitSpectra {
  values: Float32Array;
  positions: number[];
  velocities: number[];
  unit: string;
}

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
  colours: ReturnType<typeof useBoardColours>['values'];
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
      <BoardMap
        title="As observed"
        about={about}
        values={values}
        shape={[nchannels, n]}
        range={range}
        size={[side, side]}
        colours={colours}
        cursor={hover}
        onCursor={setHover}
        onPick={([position]) => onPick(position)}
        label="The spectra along the slit"
        lines={
          picked !== null && (
            <rect className="map-mark" x={picked} y={0} width={1} height={nchannels} />
          )
        }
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
      />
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
