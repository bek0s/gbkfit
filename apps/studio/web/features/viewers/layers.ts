// The arrays of a cube or a map that a viewer shows, one at a time.
import type { ErrorKind, MapSource } from '@/shared/api/queries';

// Its data, always the first, their errors or their mask, each an array of a
// file (of a map, maybe one of the images of an array of several)
export interface Layer extends MapSource {
  key: 'data' | 'error' | 'mask';
  title: string;
  unit: string | null;
  // Of errors, what they are
  errors?: ErrorKind;
}
