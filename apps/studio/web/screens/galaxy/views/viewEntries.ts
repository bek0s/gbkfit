import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { entryOf, extraContent, titleOf, type Content } from './content';
import type { ViewsScope } from './context';

// Why a flat galaxy is not drawn edge-on
export const FLAT = 'Its disks are thin: edge-on, a line';

// The menu of what a view shows: the galaxy through the observation chosen, the galaxy itself,
// and the extra outputs of the library, as the server lists them. Current: what the view shows
// now; null for a view to add.
export function viewEntries(
  current: Content | null,
  { seenBy, isFlat, whole }: ViewsScope,
  choose: (content: Content) => void,
): MenuEntry[] {
  const entry = (content: Content, description: string, disabled = false): MenuEntry => {
    const isCurrent = current !== null && entryOf(content) === entryOf(current);
    return {
      label: titleOf(content),
      description,
      current: isCurrent,
      disabled,
      onClick: () => isCurrent || choose(content),
    };
  };
  const extras = (whole?.extras ?? []).filter(({ ndim }) => ndim >= 1 && ndim <= 3);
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
      'Light, velocity and dispersion, at the orientation of its parameters',
    ),
    entry(
      { kind: 'map', orientation: 'face-on', quantity: 'light' },
      'Light, velocity (its motions in its plane) and dispersion',
    ),
    entry(
      { kind: 'map', orientation: 'edge-on', quantity: 'light' },
      isFlat ? FLAT : 'Light, velocity and dispersion',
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
