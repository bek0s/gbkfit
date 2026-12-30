import { lazy, Suspense } from 'react';
import { Waiting } from '@/shared/ui/state/Waiting';
import { KeptView } from './KeptView';
import { useVolume } from './useVolume';

// three.js is large, so it is loaded when the view is first shown
const Volume3D = lazy(() => import('./Volume3D'));

// The light of the galaxy as a volume that can be turned
export const VolumeView = () => (
  <KeptView answer={useVolume()}>
    {(volume) => (
      <Suspense fallback={<Waiting />}>
        <Volume3D volume={volume} />
      </Suspense>
    )}
  </KeptView>
);
