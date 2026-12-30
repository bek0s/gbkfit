import { lazy, Suspense, useState } from 'react';
import { useGalaxyLight } from '@/entities/galaxy/lightIn3d';
import { isSame } from '@/shared/lib/same';
import { Waiting } from '@/shared/ui/state/Waiting';
import { useGalaxyViews } from '../context';
import { KeptView } from '../KeptView';
import { partOf, type CloseUp } from './closeUp';

// three.js is large, so it is loaded when the view is first shown
const LightCanvas = lazy(() => import('./LightCanvas'));

// The light of the galaxy in 3D. The part that the user looks at is drawn finely.
export function LightView() {
  const { galaxy, scale } = useGalaxyViews();
  const [view, setView] = useState<CloseUp | null>(null);
  const answer = useGalaxyLight(galaxy, (light) => view && partOf(view, light));
  return (
    <KeptView answer={answer}>
      {(light) => (
        <Suspense fallback={<Waiting />}>
          <LightCanvas
            light={light}
            scale={scale}
            onView={(next) => setView((was) => (isSame(was, next) ? was : next))}
          />
        </Suspense>
      )}
    </KeptView>
  );
}
