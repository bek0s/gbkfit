import { handleProps } from '@/shared/ui/hooks/drag';
import styles from './Knob.module.css';
import type { PlaneScale } from './Plane';

// A round handle on a plane, which says where it is dragged to, unless the plane does
export const Knob = ({
  at: [x, y],
  place,
  radius,
  onMove,
}: {
  at: [x: number, y: number];
  place: PlaneScale;
  // px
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
