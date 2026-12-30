// The bar of tools of a view of a board. From left to right: the tools that every view of the
// observation has, the tools of the view, the field of the maps, if the view has maps, and Export.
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
  // The exports of the view. They stand after those of the board.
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
