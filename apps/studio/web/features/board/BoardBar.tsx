// The bar of the tools of a view of a board: those that come first, if it is
// of the observation, then its own, and at its end the field of its maps, if
// it has one, and Export.
import type { ReactNode } from 'react';
import { MapField } from '@/shared/map/MapTools';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { ToolBar, ToolMenu } from '@/shared/ui/view/ToolBar';
import type { Field } from './state';
import { useBoardTools } from './tools';

export function BoardBar({
  field,
  ofObservation = true,
  exports: own = [],
  children,
}: {
  field?: Field;
  ofObservation?: boolean;
  // What the view exports of its own, after what the board does
  exports?: MenuEntry[];
  children?: ReactNode;
}) {
  const { first, exports } = useBoardTools();
  return (
    <ToolBar
      end={
        <>
          {field && <MapField look={field} />}
          <ToolMenu side="end" label="Export" text="Export" entries={[...exports, ...own]} />
        </>
      }
    >
      {ofObservation && first}
      {children}
    </ToolBar>
  );
}
