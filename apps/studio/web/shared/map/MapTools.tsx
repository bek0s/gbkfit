// The tools for the maps of a viewer, in the bar over the maps.
import { significant } from '@/shared/lib/format';
import { IconButton } from '@/shared/ui/button/IconButton';
import { SelectIcon, ZoomSelectionIcon } from '@/shared/ui/icons/icons';
import { FieldTool, ToolGroup } from '@/shared/ui/view/ToolBar';
import { sizeOf } from './pixels';
import type { MapLook } from './useMapLook';

const ZOOM = 1.5;

// The button that lets a drag select a box, and the button that zooms to the selected box
export function SelectTools({
  look: { isSelecting, setSelecting, selection, zoom },
}: {
  look: MapLook;
}) {
  return (
    <ToolGroup>
      <IconButton
        label={isSelecting ? 'Select: on (a drag draws a box)' : 'Select a box of the map'}
        pressed={isSelecting}
        onClick={() => setSelecting(!isSelecting)}
      >
        <SelectIcon />
      </IconButton>
      <IconButton
        label="Zoom to the selection"
        disabled={selection === null}
        onClick={() => selection && zoom.zoomTo(selection)}
      >
        <ZoomSelectionIcon />
      </IconButton>
    </ToolGroup>
  );
}

// The width of the shown part of the map, with buttons to zoom. The width is in arcsec, or in
// pixels if the size of the pixels on the sky is not known.
export function MapField({ look: { zoom, frame } }: { look: Pick<MapLook, 'zoom' | 'frame'> }) {
  const [across] = sizeOf(zoom.shown);
  return (
    <FieldTool
      text={frame ? `${significant(across * Math.abs(frame.step[0]), 3)}″` : `${across} px`}
      whole="The whole map (double click)"
      onWider={zoom.zoomed ? () => zoom.zoomBy(1 / ZOOM) : undefined}
      onNarrower={zoom.closest ? undefined : () => zoom.zoomBy(ZOOM)}
      onWhole={zoom.zoomed ? zoom.whole : undefined}
    />
  );
}
