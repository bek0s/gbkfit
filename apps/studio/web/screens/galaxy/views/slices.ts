import type { GalaxyVolume } from '@/entities/galaxy/queries';

// The fractions of the light of the plane that that of the slices above it falls to
const FRACTIONS = [0.5, 0.1];

// A slice of the light of a galaxy along its plane
interface Slice {
  // Above the plane, arcsec
  height: number;
  values: Float32Array;
}

// The slices of a volume that show how its light falls off: its plane, then the first above it
// with each fraction of its light, or the last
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
