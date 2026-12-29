import type { ComponentProps, Ref } from 'react';
import { MapPanel } from '@/shared/map/MapPanel';
import { SelectTools } from '@/shared/map/MapTools';
import { PaneTools } from './paneTools';
import styles from './ViewMap.module.css';

// A map in the middle of a view, and the tools of what is selected on it in the
// head of the view
export const ViewMap = ({
  ref,
  isStale,
  ...map
}: ComponentProps<typeof MapPanel> & {
  // The element that it fills
  ref?: Ref<HTMLDivElement>;
  // Whether it is the last one drawn, before an error
  isStale?: boolean;
}) => (
  <div className={styles.map} ref={ref} data-stale={isStale || undefined}>
    <MapPanel {...map} />
    <PaneTools>
      <SelectTools look={map.look} />
    </PaneTools>
  </div>
);
