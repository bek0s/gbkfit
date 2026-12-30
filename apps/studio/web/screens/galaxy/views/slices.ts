import type { GalaxyVolume } from '@/entities/galaxy/queries';

// The slices above the plane are where the light has fallen to these fractions of that in the plane
const FRACTIONS = [0.5, 0.1];

// A slice through the light of a galaxy, parallel to its plane
interface Slice {
  // The height above the plane, in arcsec
  height: number;
  values: Float32Array;
}

// The slices to show: the plane, and for each fraction the first slice above it that is as faint,
// or the last slice if none is
export function slicesOf(volume: GalaxyVolume): Slice[] {
  const [nz, ny, nx] = volume.shape;
  const plane = Math.round(Math.min(Math.max(volume.plane, 0), nz - 1));
  const sliceAt = (z: number) => volume.values.subarray(z * nx * ny, (z + 1) * nx * ny);
  const lights = Array.from({ length: nz }, (_, z) =>
    sliceAt(z).reduce((sum, value) => sum + Math.max(0, value), 0),
  );
  const fallenTo = (fraction: number) => {
    const z = lights.findIndex((light, z) => z > plane && light <= fraction * lights[plane]);
    return z === -1 ? nz - 1 : z;
  };
  return [...new Set([plane, ...FRACTIONS.map(fallenTo)])].map((z) => ({
    height: (z - plane) * volume.depth_scale,
    values: sliceAt(z),
  }));
}
