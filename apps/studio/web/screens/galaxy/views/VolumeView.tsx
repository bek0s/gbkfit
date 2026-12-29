import { lazy, Suspense } from 'react';
import { Waiting } from '@/shared/ui/state/Waiting';
import { KeptView } from './KeptView';
import { useVolume } from './useVolume';

// Its library is large: it is loaded once it is shown
const Volume3D = lazy(() => import('./Volume3D'));

// The light of the galaxy as a volume to turn
export const VolumeView = () => (
  <KeptView answer={useVolume()}>
    {(volume) => (
      <Suspense fallback={<Waiting />}>
        <Volume3D volume={volume} />
      </Suspense>
    )}
  </KeptView>
);
