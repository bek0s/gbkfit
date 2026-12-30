import { useGalaxyVolume } from '@/entities/galaxy/queries';
import { useLastAnswer } from '@/shared/lib/useLast';
import { useGalaxyViews } from './context';

// The number of voxels across the volume
const VOXELS = 96;

// The light of the galaxy in 3D, face-on, so z runs along its axis. All views that need a volume
// use this one.
export function useVolume() {
  const { galaxy } = useGalaxyViews();
  return useLastAnswer(useGalaxyVolume({ ...galaxy, size: VOXELS }));
}
