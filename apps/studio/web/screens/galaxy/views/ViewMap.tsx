import type { ComponentProps, Ref } from 'react';
import { MapPanel } from '@/shared/map/MapPanel';
import { SelectTools } from '@/shared/map/MapTools';
import { PaneTools } from './paneTools';
import styles from './ViewMap.module.css';

// A map in the middle of a view. The tools for its selection are in the head of the view.
export const ViewMap = ({
  ref,
  isStale,
  ...map
}: ComponentProps<typeof MapPanel> & {
  // The element that the map fills
  ref?: Ref<HTMLDivElement>;
  // Whether the map is out of date, because no newer one could be made
  isStale?: boolean;
}) => (
  <div className={styles.map} ref={ref} data-stale={isStale || undefined}>
    <MapPanel {...map} />
    <PaneTools>
      <SelectTools look={map.look} />
    </PaneTools>
  </div>
);
