import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { entryOf, extraContent, viewTitleOf, type Content } from './content';
import type { ViewsScope } from './context';

// The reason why a flat galaxy is not drawn edge-on
export const FLAT = 'Its disks are thin: edge-on, a line';

// The menu of the contents of a view: the galaxy through the chosen observation, the galaxy itself,
// and the extra outputs that the server lists. `current` is what the view shows now; null for a new
// view.
export function viewEntries(
  current: Content | null,
  { seenBy, isFlat, whole }: ViewsScope,
  choose: (content: Content) => void,
): MenuEntry[] {
  const entry = (content: Content, description: string, disabled = false): MenuEntry => {
    const isCurrent = current !== null && entryOf(content) === entryOf(current);
    return {
      label: viewTitleOf(content),
      description,
      current: isCurrent,
      disabled,
      onClick: () => isCurrent || choose(content),
    };
  };
  const extras = whole?.extras ?? [];
  return [
    { section: seenBy ? `Through ${seenBy}` : 'Through an observation' },
    entry(
      { kind: 'seen' },
      seenBy
        ? 'Its cube or maps, as the observation records them: channels, spectra, moments'
        : 'Choose what sees the galaxy, under Seen by',
      !seenBy,
    ),
    { section: 'The galaxy itself' },
    entry(
      { kind: 'map', orientation: 'sky', quantity: 'light' },
      'Brightness, velocity and dispersion, at the orientation of its parameters',
    ),
    entry(
      { kind: 'map', orientation: 'face-on', quantity: 'light' },
      'Brightness, velocity (its motions in its plane) and dispersion',
    ),
    entry(
      { kind: 'map', orientation: 'edge-on', quantity: 'light' },
      isFlat ? FLAT : 'Brightness, velocity and dispersion',
      isFlat,
    ),
    entry(
      { kind: 'profiles', quantity: 'speed' },
      'Every trait along the radius: speeds, dispersion, density, orientation',
    ),
    entry({ kind: 'mass' }, 'The circular speeds of its mass and of each part'),
    entry({ kind: 'slices' }, 'Its light in 3d, at heights above its plane'),
    entry({ kind: '3d' }, 'Its light as a volume to turn'),
    entry(
      { kind: 'pv', axis: 'major' },
      'Its cube along a slit through its centre, on the major or the minor axis of its main component, with its rotation over it',
    ),
    ...(extras.length ? [{ section: 'Extra outputs of the library' }] : []),
    ...extras.map((extra) => entry(extraContent(extra), extra.description)),
  ];
}
