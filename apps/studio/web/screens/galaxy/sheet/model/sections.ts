// Where the model shows what a component has: in its geometry, its traits, its light
// or its physics.
import { partsOfType, settingsOfType, type PartInfo } from '@/entities/galaxy/parts';
import { memberOf, optionTitle, propertiesOf } from '@/entities/library/schema';
import { ownedBy } from '@/entities/parameter/owners';
import type { Param } from '@/entities/parameter/param';
import type { Options, Path } from '@/shared/lib/options';
import type { GalaxySheetScope } from '../context';

// With the rings of a component, or its shells, or the nodes of the traits of a
// spheroid: their width and interpolation, the sides of a cone, and what gives each
// ring its own centre or orientation, which goes with the frame, if it has one
const RING_OPTIONS = ['sides', 'rstep', 'interp', 'loose', 'tilted'];
const FRAME_OPTIONS = ['loose', 'tilted'];
// The extent of a spheroid
const EXTENT_OPTIONS = ['rmax'];
// The frame: the centre of a component, and the depth of a point, its systemic
// velocity, its orientation, and the wall of a cone
const FRAME_PARAMS = ['xpos', 'ypos', 'depth', 'vsys', 'posa', 'incl', 'wall'];
// How it moves: the orbits of a spheroid, the velocity ellipsoid of a Jeans one, the
// kinematics of a point
const MOTION_OPTIONS = ['alignment', 'norbits', 'turns', 'seed', 'tolerance'];
const MOTION_PARTS = ['anisotropy', 'kinematics'];
// Its light: its lines or bands and their unit, its self-absorption, and the
// extinction law of its dust
const LIGHT_PARTS = ['lines', 'bands', 'self_absorption', 'law'];
const LIGHT_OPTIONS = ['unit'];
// How it holds itself up, and what it is made of
const PHYSICS_PARTS = ['pressure_support', 'clouds', 'rhtraits', 'equilibrium'];

export interface Sections {
  geometry: {
    // Its rings: a part of it, or a setting of a spheroid, which its profile and its
    // traits take; and their options
    rings: { option: string; title: string; isPart: boolean } | null;
    ringOptions: string[];
    extent: string[];
    frame: Param[];
    frameOptions: string[];
    parts: PartInfo[];
    // Its settings of no other place
    others: string[];
  };
  // Its lists of traits
  traits: PartInfo[];
  light: { params: Param[]; options: string[]; parts: PartInfo[] };
  physics: {
    motion: { params: Param[]; options: string[]; parts: PartInfo[] };
    parts: PartInfo[];
    // Whether the pressure support takes the gas disks of the mass
    hasFluid: boolean;
  };
}

// Whether a parameter is of a key of its component, e.g. 'disk_posa' of 'posa'
export const isOfKey = ({ name }: Param, key: string) => name === key || name.endsWith(`_${key}`);

export function sectionsOf(
  component: Options,
  path: Path,
  { defs, types, params }: Pick<GalaxySheetScope, 'defs' | 'types' | 'params'>,
): Sections {
  const parts = partsOfType(defs, types, component.type);
  const settings = settingsOfType(defs, types, component.type);
  const pick = (keys: string[]) => keys.filter((key) => settings.includes(key));
  const isAmong = (options: string[]) => (part: PartInfo) => options.includes(part.option);
  const nodes = parts.find(({ def }) => def === 'Nodes');
  const placed = parts.filter((part) => part !== nodes && !isAmong(MOTION_PARTS)(part));
  const light = placed.filter(isAmong(LIGHT_PARTS));
  const physics = placed.filter(isAmong(PHYSICS_PARTS));
  const rest = placed.filter((part) => !light.includes(part) && !physics.includes(part));
  const isTraits = ({ family, many }: PartInfo) => family !== null && many;
  // Its own parameters, but those of its frame, are of its motion, or of its light,
  // e.g. the flux of a point
  const own = ownedBy(params, path, true);
  const frame = own.filter((param) => FRAME_PARAMS.some((key) => isOfKey(param, key)));
  const others = own.filter((param) => !frame.includes(param));
  // Of a shape with options of motion, e.g. a spheroid of orbits, they are of that
  const isMoved = pick(MOTION_OPTIONS).length > 0;
  const frameOptions = frame.length > 0 ? pick(FRAME_OPTIONS) : [];
  const { rnodes } = propertiesOf(memberOf(defs, 'component', component.type));
  const elsewhere = [
    ...RING_OPTIONS,
    ...EXTENT_OPTIONS,
    ...MOTION_OPTIONS,
    ...LIGHT_OPTIONS,
    'rnodes',
    'fluid',
  ];
  return {
    geometry: {
      rings: nodes
        ? { option: nodes.option, title: nodes.title, isPart: true }
        : settings.includes('rnodes')
          ? { option: 'rnodes', title: optionTitle(rnodes, 'rnodes'), isPart: false }
          : null,
      ringOptions: pick(RING_OPTIONS).filter((key) => !frameOptions.includes(key)),
      extent: pick(EXTENT_OPTIONS),
      frame,
      frameOptions,
      parts: rest.filter((part) => !isTraits(part)),
      others: settings.filter((key) => !elsewhere.includes(key)),
    },
    traits: rest.filter(isTraits),
    light: { params: isMoved ? [] : others, options: pick(LIGHT_OPTIONS), parts: light },
    physics: {
      motion: {
        params: isMoved ? others : [],
        options: pick(MOTION_OPTIONS),
        parts: parts.filter(isAmong(MOTION_PARTS)),
      },
      parts: physics,
      hasFluid: settings.includes('fluid'),
    },
  };
}
