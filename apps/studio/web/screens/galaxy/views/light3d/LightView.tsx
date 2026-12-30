import { lazy, Suspense, useState } from 'react';
import { useGalaxyLight, type GalaxyLight } from '@/entities/galaxy/lightIn3d';
import { isSame } from '@/shared/lib/same';
import type { LastAnswer } from '@/shared/lib/useLast';
import { Waiting } from '@/shared/ui/state/Waiting';
import { hasLight, useGalaxyViews } from '../context';
import { KeptView } from '../KeptView';
import { partOf, type CloseUp } from './closeUp';

// three.js is large, so it is loaded when the view is first shown
const LightCanvas = lazy(() => import('./LightCanvas'));

// What the scene shows when there is no light. The scene itself stays, because it keeps the side that
// is looked at.
const UNLIT: LastAnswer<GalaxyLight> = {
  data: {
    volumes: [],
    sheets: [],
    face_on: [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ],
    field_width: 1,
    brightest: 0,
  },
  error: null,
  isStale: false,
};

// The light of the galaxy in 3D. The part that the user looks at is drawn finely.
export function LightView() {
  const views = useGalaxyViews();
  const { galaxy, isolated, scale } = views;
  const [view, setView] = useState<CloseUp | null>(null);
  const isLit = hasLight(views);
  const answer = useGalaxyLight(
    isLit ? { ...galaxy, component: isolated } : null,
    (light) => view && partOf(view, light),
  );
  return (
    <KeptView answer={isLit ? answer : UNLIT}>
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
