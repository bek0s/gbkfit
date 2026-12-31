// Where the model shows the options, parts and parameters of a component: under geometry, traits,
// light or physics
import { partsOfType, settingsOfType, type PartInfo } from '@/entities/galaxy/parts';
import { memberOf, optionTitle, propertiesOf } from '@/entities/library/schema';
import { ownedBy } from '@/entities/parameter/owners';
import type { Param } from '@/entities/parameter/param';
import type { Options, Path } from '@/shared/lib/options';
import type { GalaxySheetScope } from '../context';

// Options that go with the rings, the shells or the nodes of a component: their width and
// interpolation, the sides of a cone, and the options that give each ring its own centre or
// orientation. The last ones move to the frame if the component has one.
const RING_OPTIONS = ['sides', 'rstep', 'interp', 'loose', 'tilted'];
const FRAME_OPTIONS = ['loose', 'tilted'];
// The extent of a spheroid or a bar
const EXTENT_OPTIONS = ['rmax'];
// The parameters of the frame: the centre of a component, the depth of a point, the systemic
// velocity, the orientation, the wall of a cone, and the azimuth and the pattern speed of a bar
const FRAME_PARAMS = ['xpos', 'ypos', 'depth', 'vsys', 'posa', 'incl', 'wall', 'azim', 'omega'];
// The options and parts of the motion: the orbits of a spheroid, the velocity ellipsoid of a Jeans
// spheroid, and the kinematics of a point
const MOTION_OPTIONS = ['alignment', 'norbits', 'turns', 'seed', 'tolerance'];
const MOTION_PARTS = ['anisotropy', 'kinematics'];
// The parts and options of the light: the lines or bands and their unit, the self-absorption, and
// the extinction law of dust
const LIGHT_PARTS = ['lines', 'bands', 'self_absorption', 'law'];
const LIGHT_OPTIONS = ['unit'];
// The parts of the physics: what supports the component, and what it consists of
const PHYSICS_PARTS = ['pressure_support', 'clouds', 'rhtraits', 'equilibrium'];

export interface Sections {
  geometry: {
    // The radii of the component: a part of it, or, for a spheroid, a setting that its profile and
    // its traits use. `ringOptions` are the options that go with them.
    rings: { option: string; title: string; isPart: boolean } | null;
    ringOptions: string[];
    extent: string[];
    frame: Param[];
    frameOptions: string[];
    parts: PartInfo[];
    // Settings that belong nowhere else
    others: string[];
  };
  // The lists of traits
  traits: PartInfo[];
  light: { params: Param[]; options: string[]; parts: PartInfo[] };
  physics: {
    motion: { params: Param[]; options: string[]; parts: PartInfo[] };
    parts: PartInfo[];
    // Whether the component has the option `fluid`, the gas disks of the mass for its pressure
    // support
    hasFluid: boolean;
  };
}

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
  // The parameters of the component itself. Those outside the frame belong to the light, e.g. the
  // flux of a point.
  const own = ownedBy(params, path, true);
  const frame = own.filter(({ key }) => FRAME_PARAMS.includes(key));
  const others = own.filter((param) => !frame.includes(param));
  // If the component has options of motion, as a spheroid of orbits has, its other parameters
  // belong to the motion instead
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
