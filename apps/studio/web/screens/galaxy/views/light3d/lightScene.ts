// The scene of the light of a galaxy, drawn with three.js and WebGL2. A drag turns it, the wheel
// zooms, and the axis of the galaxy points up. The view has no perspective, as on the sky.
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { GalaxyLight } from '@/entities/galaxy/lightIn3d';
import type { CloseUp } from './closeUp';
import { coverMesh } from './coverMesh';
import { drawnLight, type DrawnLight } from './lightMeshes';
import { COLOUR_FRAGMENT } from './shaders';

// The height of the view before it is zoomed. The unit of the scene is the width of the field of
// the maps.
const HEIGHT = 1.2;

// The side that is shown first: from above the plane of the galaxy, a little less than 30 degrees
const FIRST_SIDE = new THREE.Vector3(0, -2, 1);

// How far away the camera is. Without perspective this changes nothing, but it must be out of the
// light.
const DISTANCE = 100;

// A picture that takes longer than this is slow (ms), and has this many times fewer pixels along
// each side while it is turned
const SLOW_MS = 100;
const COARSER = 3;

export interface LightScene {
  show: (light: GalaxyLight) => void;
  /** Take the colours of the light (see lightColours). */
  colour: (pixels: Uint8ClampedArray<ArrayBuffer>) => void;
  /** Take the size of its place, in pixels of the page. */
  resize: (width: number, height: number) => void;
  dispose: () => void;
}

/**
 * Make the scene in an element. `onView` is told what the view shows when this changes. Throws if
 * the browser has no WebGL2.
 */
export function lightScene(element: HTMLElement, onView: (view: CloseUp) => void): LightScene {
  const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: false, depth: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  element.appendChild(renderer.domElement);

  const camera = new THREE.OrthographicCamera(-1, 1, HEIGHT / 2, -HEIGHT / 2, 0, 2 * DISTANCE);
  camera.up.set(0, 0, 1);
  camera.position.copy(FIRST_SIDE).setLength(DISTANCE);
  const controls = new OrbitControls(camera, renderer.domElement);

  // The sum of the light along each line of sight
  const sum = new THREE.WebGLRenderTarget(1, 1, {
    format: THREE.RedFormat,
    type: THREE.HalfFloatType,
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    depthBuffer: false,
    samples: 4,
  });
  let light: DrawnLight | null = null;
  const colours = new THREE.DataTexture(new Uint8Array(4), 1, 1);
  const painter = coverMesh(COLOUR_FRAGMENT, {
    sum: { value: sum.texture },
    colours: { value: colours },
  });

  // Without a graphics card a picture takes long. While such a view is turned it is drawn with
  // fewer pixels, so that it follows the pointer.
  let isTurning = false;
  // How many pictures with all pixels were slow, one after the other. A single one can have waited
  // for something else, e.g. for new light.
  let nslow = 0;
  const draw = () => {
    if (!light) return;
    const { width, height } = renderer.domElement;
    const coarser = isTurning && nslow > 1 ? COARSER : 1;
    sum.setSize(Math.ceil(width / coarser), Math.ceil(height / coarser));
    renderer.setRenderTarget(sum);
    renderer.render(light.group, camera);
    renderer.setRenderTarget(null);
    renderer.render(painter, camera);
    if (coarser > 1) return;
    // The browser calls for the next picture when this one is done
    const began = performance.now();
    requestAnimationFrame(() => {
      if (performance.now() - began < SLOW_MS) nslow = 0;
      else if (isTurning) nslow += 1;
    });
  };
  // Several changes before the next picture of the screen are drawn once
  let frame = 0;
  const redraw = () => {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(draw);
  };
  const tellView = () =>
    onView({
      centre: controls.target.toArray(),
      radius: Math.hypot(camera.right, camera.top) / camera.zoom,
    });
  controls.addEventListener('start', () => {
    isTurning = true;
  });
  controls.addEventListener('end', () => {
    isTurning = false;
    if (nslow > 1) redraw();
  });
  controls.addEventListener('change', () => {
    redraw();
    tellView();
  });

  return {
    show(next) {
      light?.dispose();
      light = drawnLight(renderer, next);
      redraw();
    },
    colour(pixels) {
      colours.dispose();
      colours.image = { data: pixels, width: pixels.length / 4, height: 1 };
      colours.minFilter = colours.magFilter = THREE.LinearFilter;
      colours.needsUpdate = true;
      redraw();
    },
    resize(width, height) {
      renderer.setSize(width, height);
      camera.right = (HEIGHT / 2) * (width / height);
      camera.left = -camera.right;
      camera.updateProjectionMatrix();
      // An empty canvas would flash until the next picture
      draw();
      tellView();
    },
    dispose() {
      cancelAnimationFrame(frame);
      controls.dispose();
      light?.dispose();
      colours.dispose();
      painter.geometry.dispose();
      painter.material.dispose();
      sum.dispose();
      renderer.dispose();
      // A browser has room for only a few contexts, and frees one of its own accord much later
      renderer.forceContextLoss();
      renderer.domElement.remove();
    },
  };
}
