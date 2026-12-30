// The types of observations in the library, and the options that each accepts.
import {
  firstSentence,
  formsOfNode,
  membersOf,
  propertiesOf,
  typeOf,
  type Defs,
  type Schema,
} from '@/entities/library/schema';

// The types of observations, in the order of the library. `line` describes a type in one line.
export function kindsOf(defs: Defs | undefined): { type: string; title: string; line: string }[] {
  if (!defs) return [];
  const seen = new Set<string>();
  return membersOf(defs.observation ?? {}, defs).flatMap((m) => {
    const type = typeOf(m);
    if (type === undefined || seen.has(type)) return [];
    seen.add(type);
    return [
      { type, title: typeof m.title === 'string' ? m.title : type, line: kindLine(m.description) },
    ];
  });
}

// A description of a type in one line: the first sentence of its description, up to the first colon
export function kindLine(description: unknown): string {
  if (typeof description !== 'string') return '';
  return firstSentence(description).split(':')[0].trim();
}

// What an observation measures, and where
export interface DrawnKind {
  measures: 'spectra' | 'moments' | 'brightness';
  at: 'pixels' | 'slit' | 'regions';
}

// The types of observations that the Studio can draw
const DRAWN: Record<string, DrawnKind> = {
  pixel_spectra: { measures: 'spectra', at: 'pixels' },
  pixel_moments: { measures: 'moments', at: 'pixels' },
  pixel_brightness: { measures: 'brightness', at: 'pixels' },
  slit_spectra: { measures: 'spectra', at: 'slit' },
  region_spectra: { measures: 'spectra', at: 'regions' },
  region_moments: { measures: 'moments', at: 'regions' },
};

// The kind of an observation, by its type; undefined if the Studio cannot draw the type
// (e.g. visibilities)
export const drawnKindOf = (type: unknown): DrawnKind | undefined => DRAWN[String(type)];

// The forms that an option of a type can have
function formsOfOption(member: Schema | undefined, key: string, defs: Defs | undefined): Schema[] {
  const node = propertiesOf(member)[key];
  return node && defs ? formsOfNode(node, defs) : [];
}

// The parts of the instrument that a type of observation has, e.g. the primary beam and the PSF of
// an image
export function instrumentParts(member: Schema | undefined, defs: Defs | undefined): string[] {
  const form = formsOfOption(member, 'instrument', defs).find((f) => f.properties);
  return form ? Object.keys(propertiesOf(form)) : [];
}

// The types of a family that an option accepts, e.g. the tracers of a type of observation; null if
// the option accepts the whole family
export function familyTypesOf(
  member: Schema | undefined,
  key: string,
  defs: Defs | undefined,
): string[] | null {
  const forms = formsOfOption(member, key, defs);
  const types = forms.map(typeOf).filter((t): t is string => typeof t === 'string');
  return types.length > 0 && types.length === forms.length ? types : null;
}
