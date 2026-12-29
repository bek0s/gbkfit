// What the image plane can show: the images of the source, or the convergence or the
// magnification of the lens.
import type { Scale } from '@/shared/map/scale';
import type { ViewItem } from '@/shared/ui/view/ViewTabs';

export type Mode = 'images' | 'kappa' | 'mu';

export const MODES: ViewItem<Mode>[] = [
  { value: 'images', label: 'Images' },
  { value: 'kappa', label: 'Convergence κ' },
  { value: 'mu', label: 'Magnification μ' },
];

// What its colours run over: the light, that of the centre of the source being 1, the
// convergence, and the magnification with its sign, negative where the image is mirrored
export const COLOURS: Record<
  Mode,
  { range: [low: number, high: number]; scale: Scale; diverging: boolean }
> = {
  images: { range: [0, 1], scale: 'linear', diverging: false },
  kappa: { range: [0, 2], scale: 'linear', diverging: false },
  mu: { range: [-100, 100], scale: 'signedLog', diverging: true },
};

// The colours of the curves of each plane, tokens
export const CRITICAL = 'cat1';
export const CAUSTIC = 'cat2';
