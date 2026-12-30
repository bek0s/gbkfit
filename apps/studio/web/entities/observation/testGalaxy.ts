// The test galaxy in the picture of an observation. It is a thin disk with exponential light, an
// arctan rotation curve and a uniform dispersion. It shines in a line, or in a band if the
// observation sees bands.
//
// The user can change four numbers: its inclination, position angle, size (the scale length of its
// light) and rotation speed. The galaxy is at the centre of the field of the observation, and its
// systemic velocity is at the centre of the channels (see the server's /observations/sampling).
import { memberOf, type Defs } from '@/entities/library/schema';
import { isObject, type Options } from '@/shared/lib/options';
import { familyTypesOf } from './kinds';

export interface TestKnobs {
  inclination: number;
  angle: number;
  size: number;
  rotation: number;
}

// The name of the disk, with which the names of its parameters start, e.g. disk_incl
const DISK = 'disk';

// How far the rings reach (scale lengths) and how many rings there are in each scale length, the
// dispersion (km/s), and the turnover radius of the rotation (scale lengths)
const REACH = 4;
const RINGS_PER_SIZE = 4;
const DISPERSION = 10;
const TURNOVER = 0.5;

// The numbers that a picture starts with, for a field of a width (arcsec). The size is a twelfth of
// the field, rounded, so that the rings reach a third of the field from the centre. If the
// observation has a slit, the galaxy lies along it. `slit` is the position angle of the slit
// (degrees).
export function startKnobs(field: number | null, slit?: number): TestKnobs {
  return {
    inclination: 60,
    angle: slit === undefined ? 40 : ((slit % 360) + 360) % 360,
    size: roundSize((field ?? 400) / 12),
    rotation: 150,
  };
}

// The ranges of the four numbers, for a field of a width (arcsec)
export function knobSpans(field: number | null): Record<keyof TestKnobs, [number, number]> {
  const width = field ?? 400;
  return {
    inclination: [0, 90],
    angle: [0, 360],
    size: [roundSize(width / 60), roundSize(width / 2)],
    rotation: [0, 400],
  };
}

// The options of the test galaxy and the values of its parameters. `centre` is its position
// (arcsec) and `vsys` its systemic velocity (km/s). It shines in a line, or in a continuum if
// `lines` is false (see seesLines).
export function testGalaxy(
  knobs: TestKnobs,
  centre: [number, number],
  vsys: number,
  lines: boolean,
): { options: Options; properties: Options } {
  const options: Options = {
    components: [
      {
        type: lines ? 'line_thin_disk' : 'continuum_thin_disk',
        name: DISK,
        loose: false,
        tilted: false,
        rnodes: { max: REACH * knobs.size, sep: knobs.size / RINGS_PER_SIZE },
        rptraits: { type: 'exponential' },
        vptraits: { type: 'arctan', direction: 'tan' },
        dptraits: { type: 'uniform' },
      },
    ],
  };
  const p = (key: string) => `${DISK}_${key}`;
  const properties: Options = {
    [p('xpos')]: centre[0],
    [p('ypos')]: centre[1],
    [p('vsys')]: vsys,
    [p('posa')]: knobs.angle,
    [p('incl')]: knobs.inclination,
    [p('rpt_a')]: 1,
    [p('rpt_s')]: knobs.size,
    [p('vpt_rt')]: TURNOVER * knobs.size,
    [p('vpt_vt')]: knobs.rotation,
    [p('dpt_a')]: DISPERSION,
  };
  return { options, properties };
}

// Whether an observation sees the light of lines. Its tracer decides. Without a tracer, it has the
// first of the tracers that its type can have. Channels alone do not decide it, because the
// velocities of stars are measured in their continuum.
export function seesLines(options: Options, defs: Defs | undefined): boolean {
  const { tracer } = options;
  const given = isObject(tracer) ? tracer.type : tracer;
  const taken = familyTypesOf(memberOf(defs, 'observation', options.type), 'tracer', defs);
  return (given ?? taken?.[0] ?? 'lines') === 'lines';
}

// A size rounded to 2 significant digits
function roundSize(size: number): number {
  return Number(size.toPrecision(2));
}
