// The programs that draw the light of a galaxy on the graphics card. The first writes the bytes of
// the server into textures of light. Volumes and sheets then add their light to one picture, in
// units of the brightest light on the sky. A last program gives this picture its colours.
import { BLEND } from './closeUp';

// A sheet that is almost edge-on is drawn no brighter than this, relative to face-on. The server
// reckons with it when it finds where light can be seen (see STEEPEST in its light_box.py).
const STEEPEST = 20;

// Numbers of 16 bits lose digits below 6e-5, so the light in the textures is larger by this
const TEXTURE_SCALE = 1024;

/** What a value of a texture of light is multiplied by, to be 1 for the largest byte. */
export const TEXTURE_GAIN = 1 / TEXTURE_SCALE;

// One triangle that covers the whole picture. `place` runs from 0 to 1 over the picture.
export const COVER_VERTEX = /* glsl */ `
out vec2 place;
void main() {
  place = 0.5 + 0.5 * position.xy;
  gl_Position = vec4(position, 1.0);
}
`;

// The light of the bytes in one layer of a texture. A byte is the fourth root of its light.
export const TEXTURE_FRAGMENT = /* glsl */ `
precision highp float;
precision highp sampler3D;
out vec4 light;
uniform sampler3D bytes;
uniform int layer;
void main() {
  float root = texelFetch(bytes, ivec3(gl_FragCoord.xy, layer), 0).r;
  light = vec4(${TEXTURE_SCALE}.0 * root * root * root * root, 0.0, 0.0, 1.0);
}
`;

const HEAD = /* glsl */ `
precision highp float;
precision highp sampler3D;

// How much a finer grid counts at a place from 0 to 1 along each of its sides
vec3 blend(vec3 place) {
  return smoothstep(0.0, ${BLEND}, place) * smoothstep(0.0, ${BLEND}, 1.0 - place);
}
`;

// A volume is drawn as the back of its box, of a side of 1. The view has no perspective, so all
// rays run along one direction.
export const VOLUME_VERTEX = /* glsl */ `
out vec3 place;
// How far the place moves in the box for each unit of length towards the eye
flat out vec3 along;
void main() {
  place = position;
  along = (inverse(modelViewMatrix) * vec4(0.0, 0.0, 1.0, 0.0)).xyz;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

// The sum of the light along a ray through a volume
export const VOLUME_FRAGMENT = /* glsl */ `${HEAD}
in vec3 place;
flat in vec3 along;
out vec4 sum;
uniform sampler3D light;
uniform float gain;
// The length of a step along the ray
uniform float stride;
// Whether there is a coarser volume around this one
uniform bool isInside;
// The box of the finer volume inside this one, in places of this one; a size of 0 if there is none
uniform vec3 finerLow;
uniform vec3 finerSize;

float counts(vec3 at) {
  vec3 own = isInside ? blend(at) : vec3(1.0);
  vec3 finer = finerSize.x > 0.0 ? blend((at - finerLow) / finerSize) : vec3(0.0);
  return own.x * own.y * own.z * (1.0 - finer.x * finer.y * finer.z);
}

void main() {
  vec3 ends = (step(0.0, along) - place) / along;
  // At an edge of the box a ray can miss it by a rounding error
  float span = max(min(ends.x, min(ends.y, ends.z)), 0.0);
  float n = max(ceil(span / stride), 1.0);
  vec3 move = along * span / n;
  float total = 0.0;
  for (float k = 0.5; k < n; k++) {
    vec3 at = place + k * move;
    total += texture(light, at).r * counts(at);
  }
  sum = vec4(total * gain * span / n, 0.0, 0.0, 1.0);
}
`;

// A sheet is a mesh of its rings. `flatPlace` is the place of a vertex in the image, in arcsec.
// `area` is the area that a unit of the image covers in space, as a vector along its normal.
export const SHEET_VERTEX = /* glsl */ `
in vec2 flatPlace;
in vec3 area;
uniform float fieldWidth;
out vec2 place;
out float facing;
void main() {
  place = flatPlace;
  facing = (modelViewMatrix * vec4(area, 0.0)).z * fieldWidth;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

// The light of a sheet. A piece has the same light from any side, so it is brighter where it covers
// a smaller area of the picture.
export const SHEET_FRAGMENT = /* glsl */ `${HEAD}
in vec2 place;
in float facing;
out vec4 sum;
// The image of the whole sheet, and the finer one inside it, each with its low corner and its size
// in arcsec. The size is 0 if there is no finer one.
uniform sampler2D whole;
uniform vec2 wholeLow;
uniform float wholeSize;
uniform float wholeGain;
uniform sampler2D finer;
uniform vec2 finerLow;
uniform float finerSize;
uniform float finerGain;

void main() {
  vec2 at = (place - wholeLow) / wholeSize;
  vec2 isIn = step(0.0, at) * step(at, vec2(1.0));
  float light = isIn.x * isIn.y * wholeGain * texture(whole, at).r;
  if (finerSize > 0.0) {
    at = (place - finerLow) / finerSize;
    vec3 weight = blend(vec3(at, 0.5));
    light = mix(light, finerGain * texture(finer, at).r, weight.x * weight.y);
  }
  sum = vec4(light / max(abs(facing), ${(1 / STEEPEST).toFixed(3)}), 0.0, 0.0, 1.0);
}
`;

// The colours of the light (see lightColours)
export const COLOUR_FRAGMENT = /* glsl */ `
precision highp float;
in vec2 place;
out vec4 colour;
uniform sampler2D sum;
uniform sampler2D colours;
void main() {
  float light = texture(sum, place).r;
  float n = float(textureSize(colours, 0).x);
  float at = sqrt(sqrt(clamp(light, 0.0, 1.0)));
  colour = texture(colours, vec2((at * (n - 1.0) + 0.5) / n, 0.5));
}
`;
