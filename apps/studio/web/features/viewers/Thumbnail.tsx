// A map drawn small, as a picture of what it is (e.g. a dataset, or the
// light of a galaxy, in the recipe of a fit): its values in the colours of
// the user's map (sequential), or diverging about zero (e.g. velocities
// centred on their median), over their robust range (see robustRange),
// its first row at the bottom, as the sky is shown; where it has no value,
// the colour of the page. In a square, it keeps its shape on the sky (its
// pixels of a ratio of their height to their width), its pixels sharp.
import { useEffect, useRef } from 'react';
import { useDatasetPicture } from '@/shared/api/queries';
import { rampColour, rampStops, useColourMap, useScheme } from '@/shared/design/colours';
import { robustRange } from '@/shared/map/MapPanel';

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
  // (drawn again in the colours of another theme, scheme or colour map)
  const scheme = useScheme();
  const map = useColourMap();
  useEffect(() => {
    const element = canvas.current;
    if (!element || !values || width * height !== values.length) return;
    element.width = width;
    element.height = height;
    const context = element.getContext('2d');
    if (!context) return;
    const stops = rampStops(diverging);
    const [low, high] = robustRange(values, diverging ? 'zero' : 'sequential');
    const image = context.createImageData(width, height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const value = values[y * width + x];
        // (the first row at the bottom)
        const at = ((height - 1 - y) * width + x) * 4;
        if (!Number.isFinite(value)) continue;
        const [r, g, b] = rampColour(stops, (value - low) / (high - low || 1));
        image.data.set([r, g, b, 255], at);
      }
    }
    context.putImageData(image, 0, 0);
  }, [values, width, height, diverging, scheme, map]);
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
