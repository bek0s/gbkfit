import { useGalaxyVolume } from '@/entities/galaxy/queries';
import { useLastAnswer } from '@/shared/lib/useLast';
import { useGalaxyViews } from './context';

// The voxels across the volume
const VOXELS = 96;

// The light of the galaxy in 3d, face-on so that z is along its axis: one volume for all the
// views of it
export function useVolume() {
  const { galaxy } = useGalaxyViews();
  return useLastAnswer(useGalaxyVolume({ ...galaxy, size: VOXELS }));
}
