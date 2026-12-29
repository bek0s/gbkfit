// A map drawn small, as a picture of what it is (e.g. a dataset, or the
// light of a galaxy, in the recipe of a fit): its values in the colours of
// the user's map (sequential), or diverging about zero (e.g. velocities
// centred on their median), over their robust range (see robustRange),
// its first row at the bottom, as the sky is shown; where it has no value,
// the colour of the page. In a square, it keeps its shape on the sky (its
// pixels of a ratio of their height to their width), its pixels sharp.
import { useEffect, useRef } from 'react';
import { useDatasetPicture } from '@/shared/api/queries';
import { useRamp } from '@/shared/design/ramp';
import { paintRaster } from '@/shared/map/paint';
import { robustRange } from '@/shared/map/range';

export function Thumbnail({
  values,
  width,
  height,
  diverging = false,
  ratio = 1,
  size = 44,
  label,
}: {
  values: Float32Array | null;
  width: number;
  height: number;
  diverging?: boolean;
  ratio?: number;
  size?: number;
  label: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const ramp = useRamp(diverging);
  useEffect(() => {
    if (!values || width * height !== values.length) return;
    const range = robustRange(values, diverging ? 'zero' : 'sequential');
    paintRaster(canvas.current!, { values, nx: width, ny: height }, { ramp, range });
  }, [values, width, height, diverging, ramp]);
  const scale = size / Math.max(width, height * ratio, 1);
  return (
    <span className="thumbnail" role="img" aria-label={label} style={{ width: size, height: size }}>
      <canvas ref={canvas} style={{ width: width * scale, height: height * ratio * scale }} />
    </span>
  );
}

// A dataset of a project drawn small (see useDatasetPicture): of a cube,
// its light; of maps, its velocities, if it has them
export function DatasetThumbnail({
  project,
  dataset,
  label,
  size,
}: {
  project: string;
  dataset: string | Record<string, unknown> | null;
  label: string;
  size?: number;
}) {
  const picture = useDatasetPicture(project, dataset).data;
  return (
    <Thumbnail
      values={picture?.values ?? null}
      width={picture?.width ?? 0}
      height={picture?.height ?? 0}
      diverging={picture?.kind === 'velocity'}
      ratio={picture?.pixel_ratio}
      size={size}
      label={`The dataset ${label}`}
    />
  );
}
