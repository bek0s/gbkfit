// The contents that a view of a galaxy can have. They are stored with the arrangement of the views.
import type { ExtraOutput } from '@/shared/api/contract';
import { PROFILE_QUANTITIES, type ProfileQuantity } from './Profiles';

export type Orientation = 'sky' | 'face-on' | 'edge-on';
export type ViewQuantity = 'light' | 'velocity' | 'dispersion';

export type Content =
  // The galaxy as the chosen observation records it
  | { kind: 'seen' }
  | { kind: 'map'; orientation: Orientation; quantity: ViewQuantity }
  | { kind: 'profiles'; quantity: ProfileQuantity }
  | { kind: 'mass' }
  | { kind: 'slices' }
  | { kind: '3d' }
  | { kind: 'pv'; axis: 'major' | 'minor' }
  | ExtraContent;

// An extra output of an evaluation by the library, for a component or for the whole galaxy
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

// The content that a view shows now. If no observation is chosen, a view of the galaxy as observed
// shows the galaxy itself on the sky.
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

// A short note beside the title of a view; empty if there is nothing to say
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
  { value: 'light', label: 'Brightness' },
  { value: 'velocity', label: 'Velocity' },
  { value: 'dispersion', label: 'Dispersion' },
];

// The forms of a content, e.g. the brightness, the velocity and the dispersion of a map. The head
// of the view switches between them. Empty if the content has only one form.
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

// The key of the menu entry for a content. All forms of a content have the same key.
export function entryOf(content: Content): string {
  if (content.kind === 'map') return `map ${content.orientation}`;
  if (content.kind === 'extra') return `extra ${content.name} ${JSON.stringify(content.ids)}`;
  return content.kind;
}
