import * as THREE from 'three';
import { COVER_VERTEX } from './shaders';

/** A mesh that covers the whole picture, for a program that computes each of its pixels. */
export const coverMesh = (
  fragmentShader: string,
  uniforms: Record<string, THREE.IUniform>,
): THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial> =>
  new THREE.Mesh(
    new THREE.BufferGeometry().setAttribute(
      'position',
      new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3),
    ),
    new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: COVER_VERTEX,
      fragmentShader,
      uniforms,
      blending: THREE.NoBlending,
      depthTest: false,
      depthWrite: false,
    }),
  );
