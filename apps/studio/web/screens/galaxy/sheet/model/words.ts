// What a galaxy has in a few words, for the lines of its pieces and their items.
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
import { isOfKey } from './sections';

// What says that nothing of an item is set
export const BY_DEFAULT = 'by default';

// The type of a member of a family within a sentence, e.g. 'exponential', 'NFW
// halo', 'uniform per ring'
export function typeWords(defs: Defs, family: string, type: unknown): string {
  const { label } = titled(defs, family, String(type));
  return inSentence(label).replace(/ \(per ring\)$/, ' per ring');
}

// An item of a part within a sentence, e.g. 'selection' of 'Selections'
export const wordOf = ({ title, many }: PartInfo) => inSentence(many ? singularOf(title) : title);

// The keys of an item in the configuration, for the tooltip of its title; none if
// they only say its title again, e.g. 'opacity', or 'equilibrium' of 'Dispersion
// from equilibrium'
export function keysOf(title: string, keys: string[]): string | null {
  const plain = (text: string) => ` ${text.toLowerCase().replace(/_/g, ' ')} `;
  return keys.length === 1 && plain(title).includes(plain(keys[0])) ? null : keys.join(' · ');
}

// A component, a line for each of its rings, its lines or bands, and its parts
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

// A part of the mass: its type, those of what it is made of, e.g. the profile of a
// halo, and what it follows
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

// The items of a part of what holds it: their types, the directions that they are
// along, and their heights, one each or one that they share, e.g. 'arctan,
// tangential; uniform, radial'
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

// The options of a member of a family that are set, of the keys given, each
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

// The frame of a component: how it is turned, or, of one that is not, e.g. a
// point, where it is
export function frameWords(galaxy: GalaxySheetScope, params: Param[]): string {
  const words = (key: string, text: (value: string) => string) => {
    const param = params.find((each) => isOfKey(each, key));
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

// The radii of rings: how many, and how far they reach, in kpc too where that is
// known
export function ringsWords(value: unknown, kpcPerArcsec: number | null): string {
  const radii = ringRadii(value);
  if (radii.length === 0) return 'none';
  const [first, last] = [radii[0], radii[radii.length - 1]];
  const reach = kpcPerArcsec === null ? '' : ` (${lengthText(last * kpcPerArcsec, 3)})`;
  return `${radii.length}, from ${significant(first, 4)} to ${significant(last, 4)}″${reach}`;
}
