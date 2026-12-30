// The light of a galaxy as a glowing volume, drawn on the graphics card with three.js and WebGL2.
// Each ray through the volume adds up the light of its voxels, and the colour map gives the sum its
// colour. A drag turns the volume, the wheel zooms, and the axis of the galaxy points up.
import { useElementSize } from '@mantine/hooks';
import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { GalaxyVolume } from '@/entities/galaxy/queries';
import { tableOf, useRamp } from '@/shared/design/ramp';
import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import styles from './Volume3D.module.css';

// The largest number of steps of a ray through the box
const STEPS = 320;

const VERTEX = /* glsl */ `
uniform vec3 eye;
out vec3 vOrigin;
out vec3 vDirection;
void main() {
  // The box is scaled to the proportions of the volume, so the ray is taken in the coordinates of
  // the scene
  vOrigin = eye;
  vDirection = (modelMatrix * vec4(position, 1.0)).xyz - eye;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const FRAGMENT = /* glsl */ `
precision highp float;
precision highp sampler3D;
in vec3 vOrigin;
in vec3 vDirection;
out vec4 colour;
uniform sampler3D volume;
uniform sampler2D ramp;
uniform vec3 box;
uniform float steps;
uniform float gain;

// The distances along a ray at which it enters and leaves the box
vec2 hits(vec3 origin, vec3 direction) {
  vec3 inverse = 1.0 / direction;
  vec3 t0 = (-0.5 * box - origin) * inverse;
  vec3 t1 = (0.5 * box - origin) * inverse;
  vec3 near = min(t0, t1);
  vec3 far = max(t0, t1);
  return vec2(max(max(near.x, near.y), near.z), min(min(far.x, far.y), far.z));
}

void main() {
  vec3 direction = normalize(vDirection);
  vec2 span = hits(vOrigin, direction);
  if (span.x > span.y) discard;
  span.x = max(span.x, 0.0);
  float dt = length(box) / steps;
  vec3 p = vOrigin + span.x * direction;
  // The sum of the light along the ray, as a colour of the map. Faint light fades into the
  // background.
  float sum = 0.0;
  for (float t = span.x; t < span.y; t += dt) {
    sum += texture(volume, p / box + 0.5).r * gain * dt;
    p += direction * dt;
  }
  float light = 1.0 - exp(-sum);
  if (light < 0.004) discard;
  colour = vec4(texture(ramp, vec2(light, 0.5)).rgb, smoothstep(0.0, 0.3, light));
}
`;

export default function Volume3D({ volume }: { volume: GalaxyVolume }) {
  const { ref: box, width, height } = useElementSize();
  const holder = useRef<HTMLDivElement>(null);
  const scene = useRef<{
    renderer: THREE.WebGLRenderer;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    material: THREE.ShaderMaterial;
    mesh: THREE.Mesh;
    draw: () => void;
  } | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const { stops } = useRamp();

  // The renderer, the camera and the controls are made once
  useEffect(() => {
    const element = holder.current;
    if (!element) return;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch (error) {
      setFailed(error instanceof Error ? error.message : String(error));
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    element.appendChild(renderer.domElement);
    const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
    camera.up.set(0, 0, 1);
    camera.position.set(0, -1.7, 0.85);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = false;
    const material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      transparent: true,
      side: THREE.BackSide,
      uniforms: {
        volume: { value: null },
        ramp: { value: null },
        box: { value: new THREE.Vector3(1, 1, 1) },
        eye: { value: new THREE.Vector3() },
        steps: { value: STEPS },
        gain: { value: 24 },
      },
    });
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), material);
    const world = new THREE.Scene();
    world.add(mesh);
    const draw = () => {
      material.uniforms.eye.value.copy(camera.position);
      renderer.render(world, camera);
    };
    controls.addEventListener('change', draw);
    scene.current = { renderer, camera, controls, material, mesh, draw };
    return () => {
      controls.dispose();
      material.uniforms.volume.value?.dispose();
      material.uniforms.ramp.value?.dispose();
      material.dispose();
      mesh.geometry.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      scene.current = null;
    };
  }, []);

  // The texture has a byte per voxel: the square root of the light, relative to its peak. The box
  // has the proportions of the volume.
  useEffect(() => {
    const s = scene.current;
    if (!s) return;
    const [nz, ny, nx] = volume.shape;
    let peak = 0;
    for (const v of volume.values) if (v > peak) peak = v;
    const bytes = new Uint8Array(volume.values.length);
    for (let i = 0; i < bytes.length; i++)
      bytes[i] = peak > 0 ? Math.round(255 * Math.sqrt(Math.max(0, volume.values[i]) / peak)) : 0;
    const texture = new THREE.Data3DTexture(bytes, nx, ny, nz);
    texture.format = THREE.RedFormat;
    texture.type = THREE.UnsignedByteType;
    texture.minFilter = texture.magFilter = THREE.LinearFilter;
    texture.unpackAlignment = 1;
    texture.needsUpdate = true;
    const size = new THREE.Vector3(
      nx * volume.pixel_scale,
      ny * volume.pixel_scale,
      Math.max(nz, 1) * volume.depth_scale,
    );
    size.divideScalar(Math.max(size.x, size.y, size.z));
    // The gain puts the brightest column along z near the end of the colours. A galaxy that is thin
    // in its box is then as bright as a thick one.
    let column = 0;
    for (let i = 0; i < nx * ny; i++) {
      let sum = 0;
      for (let z = 0; z < nz; z++) sum += bytes[z * nx * ny + i];
      column = Math.max(column, sum / 255);
    }
    const depth = column * (size.z / Math.max(nz, 1));
    s.material.uniforms.gain.value = depth > 0 ? 3 / depth : 24;
    s.material.uniforms.volume.value?.dispose();
    s.material.uniforms.volume.value = texture;
    s.material.uniforms.box.value.copy(size);
    s.mesh.scale.copy(size);
    s.draw();
  }, [volume]);

  // The colours follow the colour map that the user has chosen
  useEffect(() => {
    const s = scene.current;
    if (!s) return;
    const data = new Uint8Array(tableOf(stops, 256).buffer);
    const ramp = new THREE.DataTexture(data, 256, 1, THREE.RGBAFormat);
    ramp.minFilter = ramp.magFilter = THREE.LinearFilter;
    ramp.needsUpdate = true;
    s.material.uniforms.ramp.value?.dispose();
    s.material.uniforms.ramp.value = ramp;
    s.draw();
  }, [stops]);

  // The renderer has the size of its place
  useEffect(() => {
    const s = scene.current;
    if (!s || width === 0 || height === 0) return;
    s.renderer.setSize(width, height);
    s.camera.aspect = width / height;
    s.camera.updateProjectionMatrix();
    s.draw();
  }, [width, height]);

  return (
    <div className={styles.volume} ref={box} title="Drag: turn · wheel: zoom">
      <div className={styles.canvas} ref={holder} data-drawing />
      {failed && (
        <Empty>
          <Failure>The 3d view needs WebGL2: {failed}</Failure>
        </Empty>
      )}
    </div>
  );
}
