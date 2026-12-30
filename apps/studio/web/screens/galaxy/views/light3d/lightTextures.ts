// Textures of light. The server sends the fourth root of the light in bytes. The graphics card
// takes the mean of neighbouring values, which is right only for the light itself. So the light is
// written into textures of numbers of 16 bits, by the graphics card, which is much quicker at it
// than the page.
import * as THREE from 'three';
import { coverMesh } from './coverMesh';
import { TEXTURE_FRAGMENT } from './shaders';

/** A place on the graphics card with a texture of light. */
type Target = THREE.WebGLRenderTarget | THREE.WebGL3DRenderTarget;

const LIGHT = {
  format: THREE.RedFormat,
  type: THREE.HalfFloatType,
  magFilter: THREE.LinearFilter,
  depthBuffer: false,
} as const;

/** The light of a volume. The shape is (z, y, x). */
export function volumeTexture(
  renderer: THREE.WebGLRenderer,
  bytes: Uint8Array,
  [nz, ny, nx]: number[],
): Target {
  const target = new THREE.WebGL3DRenderTarget(nx, ny, nz, {
    ...LIGHT,
    minFilter: THREE.LinearFilter,
  });
  write(renderer, bytes, target);
  return target;
}

/** The light of an image. The shape is (y, x). */
export function imageTexture(
  renderer: THREE.WebGLRenderer,
  bytes: Uint8Array,
  [ny, nx]: number[],
): Target {
  // A sheet that is seen small or at a flat angle has many pixels of its image in one of the screen
  const target = new THREE.WebGLRenderTarget(nx, ny, {
    ...LIGHT,
    generateMipmaps: true,
    minFilter: THREE.LinearMipmapLinearFilter,
    anisotropy: 8,
  });
  write(renderer, bytes, target);
  return target;
}

function write(renderer: THREE.WebGLRenderer, bytes: Uint8Array, target: Target): void {
  const { width, height, depth } = target;
  const texture = new THREE.Data3DTexture(bytes as Uint8Array<ArrayBuffer>, width, height, depth);
  texture.format = THREE.RedFormat;
  texture.unpackAlignment = 1;
  texture.needsUpdate = true;
  const layer = { value: 0 };
  const writer = coverMesh(TEXTURE_FRAGMENT, { bytes: { value: texture }, layer });
  const camera = new THREE.Camera();
  for (; layer.value < depth; layer.value++) {
    renderer.setRenderTarget(target, layer.value);
    renderer.render(writer, camera);
  }
  renderer.setRenderTarget(null);
  texture.dispose();
  writer.geometry.dispose();
  writer.material.dispose();
}
