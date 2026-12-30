// Short texts that describe a galaxy, for the lines of its sections and of their items
import { lineList, lineName, ringRadii } from '@/entities/galaxy/components';
import { familyOfOption, type PartInfo } from '@/entities/galaxy/parts';
import { asHeights } from '@/entities/galaxy/traits';
import {
  choicesOf,
  formsOf,
  memberOf,
  optionTitle,
  propertiesOf,
  titled,
  type Defs,
} from '@/entities/library/schema';
import type { Param } from '@/entities/parameter/param';
import { knownText } from '@/entities/parameter/text';
import { inSentence, significant, singularOf } from '@/shared/lib/format';
import { asList, isObject, type Options } from '@/shared/lib/options';
import { lengthText } from '@/shared/lib/sky';
import type { GalaxySheetScope } from '../context';

// The summary of an item in which no option is set
export const BY_DEFAULT = 'by default';

// The title of a type for use in a sentence, e.g. 'exponential', 'NFW halo', 'uniform per ring'
export function typeWords(defs: Defs, family: string, type: unknown): string {
  const { label } = titled(defs, family, String(type));
  return inSentence(label).replace(/ \(per ring\)$/, ' per ring');
}

// The title of a part for use in a sentence, in the singular, e.g. 'selection' for 'Selections'
export const wordOf = ({ title, many }: PartInfo) => inSentence(many ? singularOf(title) : title);

// The keys of an item in the configuration, for the tooltip of its title; null if they only repeat
// the title, e.g. 'opacity' or 'equilibrium' for 'Dispersion from equilibrium'
export function keysOf(title: string, keys: string[]): string | null {
  const plain = (text: string) => ` ${text.toLowerCase().replace(/_/g, ' ')} `;
  return keys.length === 1 && plain(title).includes(plain(keys[0])) ? null : keys.join(' · ');
}

// The summary of a component: its rings, its lines or bands, and its parts, each on a line of its
// own
export function componentWords(
  { defs, kpcPerArcsec }: GalaxySheetScope,
  component: Options,
  parts: PartInfo[],
): string {
  const names = lineList(component.lines ?? component.bands).map(lineName);
  const has = ({ option, family }: PartInfo) =>
    family !== null && asList(component[option]).length > 0;
  return [
    ...(ringRadii(component.rnodes).length > 0
      ? [`Radii: ${ringsWords(component.rnodes, kpcPerArcsec)}`]
      : []),
    ...(names.length > 0
      ? [`${component.bands === undefined ? 'Lines' : 'Bands'}: ${names.join(', ')}`]
      : []),
    ...parts.filter(has).map((part) => `${part.title}: ${itemsWords(defs, part, component)}`),
  ].join('\n');
}

// The summary of a part of the mass: its type, the types of its own parts, e.g. the profile of a
// halo, and the component that it follows
export function massWords(defs: Defs, item: Options, followed: unknown): string {
  const inner = Object.entries(item).flatMap(([option, value]) =>
    option !== 'type' && isObject(value) && typeof value.type === 'string'
      ? typeWords(defs, familyOfOption(defs, 'mass_component', item.type, option) ?? '', value.type)
      : [],
  );
  return [
    typeWords(defs, 'mass_component', item.type),
    ...inner,
    ...(typeof followed === 'string' ? [`follows ${followed}`] : []),
  ].join(', ');
}

// The summary of a list of traits: their types, directions and heights, e.g. 'arctan, tangential;
// uniform, radial'. A height that the traits share is given once.
export function itemsWords(defs: Defs, part: PartInfo, holder: Options): string {
  const items = asList(holder[part.option]);
  const given = part.heights ? holder[part.heights.option] : undefined;
  const isShared = items.length > 1 && isObject(given);
  const heights = asHeights(given);
  const heightWords = (height: unknown) =>
    isObject(height) ? [`${typeWords(defs, part.heights!.family!, height.type)} in height`] : [];
  const each = items.map((item, i) =>
    [
      typeWords(defs, part.family!, item.type),
      ...(typeof item.direction === 'string' ? [directionWords(defs, part.family!, item)] : []),
      ...(isShared ? [] : heightWords(heights[i])),
    ].join(', '),
  );
  return [each.join('; '), ...(isShared ? heightWords(given) : [])].join(', ');
}

function directionWords(defs: Defs, family: string, { type, direction }: Options): string {
  const directions = choicesOf(propertiesOf(memberOf(defs, family, type)).direction);
  const title = directions?.find(({ value }) => value === direction)?.title ?? String(direction);
  return inSentence(title.split(',')[0]);
}

// A text for each of the given options that is set
export function optionsWords(defs: Defs, family: string, value: Options, keys: string[]): string[] {
  const properties = propertiesOf(formsOf(defs, family, value).form);
  const words = (key: string) => {
    const [node, set] = [properties[key], value[key]];
    const choice = choicesOf(node)?.find((each) => each.value === set);
    if (choice) return inSentence(choice.title);
    const title = inSentence(optionTitle(node, key));
    if (typeof set === 'boolean') return set ? title : `no ${title}`;
    return isObject(set) || Array.isArray(set) ? title : `${title} ${String(set)}`;
  };
  return keys.filter((key) => value[key] !== undefined).map(words);
}

// The summary of the frame of a component: its orientation, or, if it has none, e.g. for a point,
// its position
export function frameWords(galaxy: GalaxySheetScope, params: Param[]): string {
  const words = (key: string, text: (value: string) => string) => {
    const param = params.find((each) => each.key === key);
    const value = param && knownText(param, galaxy);
    return value ? [text(value)] : [];
  };
  const turned = [
    ...words('incl', (value) => `${value} inclined`),
    ...words('posa', (value) => `${value} on the sky`),
    ...words('wall', (value) => `walls at ${value} of the axis`),
  ];
  const place = [...words('xpos', (value) => value), ...words('ypos', (value) => value)];
  if (turned.length > 0) return turned.join(', ');
  return place.length > 0 ? `at ${place.join(', ')}` : '';
}

// The summary of the radii of rings: how many there are, and the first and the last. The last is
// given in kpc too if the scale is known.
export function ringsWords(value: unknown, kpcPerArcsec: number | null): string {
  const radii = ringRadii(value);
  if (radii.length === 0) return 'none';
  const [first, last] = [radii[0], radii[radii.length - 1]];
  const reach = kpcPerArcsec === null ? '' : ` (${lengthText(last * kpcPerArcsec, 3)})`;
  return `${radii.length}, from ${significant(first, 4)} to ${significant(last, 4)}″${reach}`;
}
