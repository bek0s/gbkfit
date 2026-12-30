// The modes of the image plane: the images of the source, the convergence of the lens, or its
// magnification
import type { Scale } from '@/shared/map/scale';
import type { ViewItem } from '@/shared/ui/view/ViewTabs';

export type Mode = 'images' | 'kappa' | 'mu';

export const MODES: ViewItem<Mode>[] = [
  { value: 'images', label: 'Images' },
  { value: 'kappa', label: 'Convergence κ' },
  { value: 'mu', label: 'Magnification μ' },
];

// The range and the scale of the colours in each mode. The light is 1 at the centre of the source.
// The magnification has a sign, and is negative where the image is mirrored.
export const COLOURS: Record<
  Mode,
  { range: [low: number, high: number]; scale: Scale; diverging: boolean }
> = {
  images: { range: [0, 1], scale: 'linear', diverging: false },
  kappa: { range: [0, 2], scale: 'linear', diverging: false },
  mu: { range: [-100, 100], scale: 'signedLog', diverging: true },
};

// The colours of the critical curves and of the caustics (tokens)
export const CRITICAL = 'cat1';
export const CAUSTIC = 'cat2';
