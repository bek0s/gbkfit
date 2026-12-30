// What a view of a galaxy can show, as the arrangement kept of the views says it.
import type { ExtraOutput } from '@/shared/api/contract';
import { PROFILE_QUANTITIES, type ProfileQuantity } from './Profiles';

export type Orientation = 'sky' | 'face-on' | 'edge-on';
export type ViewQuantity = 'light' | 'velocity' | 'dispersion';

export type Content =
  // The galaxy through the observation chosen, as it records it
  | { kind: 'seen' }
  | { kind: 'map'; orientation: Orientation; quantity: ViewQuantity }
  | { kind: 'profiles'; quantity: ProfileQuantity }
  | { kind: 'mass' }
  | { kind: 'slices' }
  | { kind: '3d' }
  | { kind: 'pv'; axis: 'major' | 'minor' }
  | ExtraContent;

// An extra output of the library's evaluation, of a component or of the whole
export interface ExtraContent {
  kind: 'extra';
  name: string;
  ids: Record<string, string>;
  title: string;
}

export function extraContent({ name, ids, title }: ExtraOutput): ExtraContent {
  const of = ids.component ?? (name.startsWith('total_') ? 'all' : null);
  return { kind: 'extra', name, ids, title: of ? `${title} · ${of}` : title };
}

// What a view shows: while no observation is chosen, the galaxy itself on the sky in place of
// what one sees of it
export function shownOf(content: Content, seenBy: string | null): Content {
  return content.kind === 'seen' && seenBy === null
    ? { kind: 'map', orientation: 'sky', quantity: 'velocity' }
    : content;
}

const TITLES: Record<Exclude<Content['kind'], 'map' | 'extra'>, string> = {
  seen: 'As observed',
  profiles: 'Profiles',
  mass: 'Mass model',
  slices: 'Slices of the light',
  '3d': 'In 3d',
  pv: 'Position–velocity',
};

const ORIENTATIONS: Record<Orientation, string> = {
  sky: 'On the sky',
  'face-on': 'Face-on',
  'edge-on': 'Edge-on',
};

export function viewTitleOf(content: Content): string {
  if (content.kind === 'map') return ORIENTATIONS[content.orientation];
  if (content.kind === 'extra') return content.title;
  return TITLES[content.kind];
}

// What is said beside the title of a view, if anything
export function noteOf(
  content: Content,
  { seenBy, isDusty }: { seenBy: string | null; isDusty: boolean },
): string {
  switch (content.kind) {
    case 'seen':
      return seenBy ? `by ${seenBy}` : '';
    case 'map':
      // Face-on there is no velocity on the line of sight
      return content.orientation === 'face-on' && content.quantity === 'velocity'
        ? 'speed in the plane'
        : '';
    case 'slices':
    case '3d':
      return isDusty ? 'without its dust' : '';
    default:
      return '';
  }
}

const QUANTITIES: { value: ViewQuantity; label: string }[] = [
  { value: 'light', label: 'Light' },
  { value: 'velocity', label: 'Velocity' },
  { value: 'dispersion', label: 'Dispersion' },
];

// What a view can show of the same without its menu, as the light, the velocity or the
// dispersion of a map; none of what has one form
export function viewFormsOf(content: Content): { label: string; content: Content }[] {
  switch (content.kind) {
    case 'map':
      return QUANTITIES.map(({ value, label }) => ({
        label,
        content: { ...content, quantity: value },
      }));
    case 'profiles':
      return PROFILE_QUANTITIES.map(({ value, label }) => ({
        label,
        content: { ...content, quantity: value },
      }));
    case 'pv':
      return [
        { label: 'Major axis', content: { ...content, axis: 'major' } },
        { label: 'Minor axis', content: { ...content, axis: 'minor' } },
      ];
    default:
      return [];
  }
}

// The entry of the menu that a content is of, whatever its form, as a key
export function entryOf(content: Content): string {
  if (content.kind === 'map') return `map ${content.orientation}`;
  if (content.kind === 'extra') return `extra ${content.name} ${JSON.stringify(content.ids)}`;
  return content.kind;
}
