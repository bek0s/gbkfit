// The light of a galaxy as things that three.js draws. Each adds its light to the picture.
import * as THREE from 'three';
import type { GalaxyLight, Lit, Sheet } from '@/entities/galaxy/lightIn3d';
import type { LightVolume } from '@/shared/api/contract';
import { imageTexture, volumeTexture } from './lightTextures';
import {
  SHEET_FRAGMENT,
  SHEET_VERTEX,
  TEXTURE_GAIN,
  VOLUME_FRAGMENT,
  VOLUME_VERTEX,
} from './shaders';
import { sheetMesh } from './sheetMesh';

/** The light of a galaxy in a scene. */
export interface DrawnLight {
  group: THREE.Group;
  /** Give back what the graphics card holds of it. */
  dispose: () => void;
}

/**
 * The light of a galaxy as it stands in the scene. Its plane is that of x and y, z points towards
 * us, and the unit is the width of the field of the maps. The brightest light on the sky is 1.
 */
export function drawnLight(renderer: THREE.WebGLRenderer, light: GalaxyLight): DrawnLight {
  const parts = [
    ...light.volumes.map((_, i) => volumeOf(renderer, light, i)),
    ...light.sheets.map((sheet) => sheetOf(renderer, light, sheet)),
  ];
  const group = new THREE.Group();
  const [x, y, z] = light.face_on;
  const scale = 1 / light.field_width;
  // The third axis of the sky points away from us, and that of the scene towards us
  group.matrix
    .set(...x, 0, ...y, 0, -z[0], -z[1], -z[2], 0, 0, 0, 0, 1)
    .premultiply(new THREE.Matrix4().makeScale(scale, scale, scale));
  group.matrixAutoUpdate = false;
  group.matrixWorldNeedsUpdate = true;
  for (const { mesh } of parts) group.add(mesh);
  return {
    group,
    dispose() {
      for (const { mesh, targets } of parts) {
        for (const target of targets) target.dispose();
        mesh.geometry.dispose();
        mesh.material.dispose();
      }
    },
  };
}

function volumeOf(
  renderer: THREE.WebGLRenderer,
  { volumes, field_width, brightest }: GalaxyLight,
  i: number,
) {
  const volume = volumes[i];
  const target = volumeTexture(renderer, volume.bytes, volume.shape);
  const { low, size } = boxOf(volume);
  const finer = i + 1 < volumes.length ? boxOf(volumes[i + 1]) : null;
  const mesh = new THREE.Mesh(
    new THREE.BoxGeometry().translate(0.5, 0.5, 0.5),
    addingMaterial(VOLUME_VERTEX, VOLUME_FRAGMENT, THREE.BackSide, {
      light: target.texture,
      gain: (TEXTURE_GAIN * volume.brightest * field_width) / brightest,
      stride: volume.step / field_width,
      isInside: i > 0,
      finerLow: finer ? finer.low.sub(low).divide(size) : new THREE.Vector3(),
      finerSize: finer ? finer.size.divide(size) : new THREE.Vector3(),
    }),
  );
  mesh.matrix.makeScale(...size.toArray()).setPosition(low);
  mesh.matrixAutoUpdate = false;
  return { mesh, targets: [target] };
}

function sheetOf(
  renderer: THREE.WebGLRenderer,
  { field_width, brightest }: GalaxyLight,
  sheet: Sheet,
) {
  const { position, flatPlace, area, index } = sheetMesh(sheet.rings);
  const geometry = new THREE.BufferGeometry()
    .setAttribute('position', new THREE.BufferAttribute(position, 3))
    .setAttribute('flatPlace', new THREE.BufferAttribute(flatPlace, 2))
    .setAttribute('area', new THREE.BufferAttribute(area, 3))
    .setIndex(new THREE.BufferAttribute(index, 1));
  const targets = sheet.images.map(({ bytes, shape }) => imageTexture(renderer, bytes, shape));
  const [whole, finer] = sheet.images.map((image, i) => ({
    texture: targets[i].texture,
    low: new THREE.Vector2(...image.first).subScalar(image.step / 2),
    size: image.step * image.shape[0],
    gain: (TEXTURE_GAIN * image.brightest) / brightest,
  }));
  const mesh = new THREE.Mesh(
    geometry,
    addingMaterial(SHEET_VERTEX, SHEET_FRAGMENT, THREE.DoubleSide, {
      fieldWidth: field_width,
      whole: whole.texture,
      wholeLow: whole.low,
      wholeSize: whole.size,
      wholeGain: whole.gain,
      finer: finer?.texture ?? null,
      finerLow: finer?.low ?? new THREE.Vector2(),
      finerSize: finer?.size ?? 0,
      finerGain: finer?.gain ?? 0,
    }),
  );
  return { mesh, targets };
}

// A material whose light is added to what is behind it and before it
const addingMaterial = (
  vertexShader: string,
  fragmentShader: string,
  side: THREE.Side,
  uniforms: Record<string, unknown>,
) =>
  new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader,
    fragmentShader,
    side,
    uniforms: Object.fromEntries(
      Object.entries(uniforms).map(([name, value]) => [name, { value }]),
    ),
    blending: THREE.CustomBlending,
    blendSrc: THREE.OneFactor,
    blendDst: THREE.OneFactor,
    depthTest: false,
    depthWrite: false,
  });

// The box of a volume, in arcsec from the centre of the galaxy
function boxOf({ first, step, shape: [nz, ny, nx] }: Lit<LightVolume>) {
  return {
    low: new THREE.Vector3(...first).subScalar(step / 2),
    size: new THREE.Vector3(nx, ny, nz).multiplyScalar(step),
  };
}
