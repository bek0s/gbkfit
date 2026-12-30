import { handleProps } from '@/shared/ui/hooks/drag';
import styles from './Knob.module.css';
import type { PlaneScale } from './Plane';

// A round handle on a plane. `onMove` gets the position of the pointer during a drag. It is left
// out if the plane itself takes the drag.
export const Knob = ({
  at: [x, y],
  place,
  radius,
  onMove,
}: {
  at: [x: number, y: number];
  place: PlaneScale;
  // In px
  radius: number;
  onMove?: (x: number, y: number) => void;
}) => (
  <circle
    className={styles.knob}
    cx={place.x(x)}
    cy={place.y(y)}
    r={radius}
    {...(onMove && handleProps<SVGCircleElement>((event) => onMove(...place.under(event))))}
  />
);
