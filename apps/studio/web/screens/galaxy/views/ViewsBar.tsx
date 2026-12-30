import type { ReactNode } from 'react';
import type { GalaxyPicture } from '@/entities/galaxy/queries';
import { frameAbout } from '@/shared/lib/sky';
import { MapField } from '@/shared/map/MapTools';
import type { Scale } from '@/shared/map/scale';
import { useZoom } from '@/shared/map/useZoom';
import { Button } from '@/shared/ui/button/Button';
import { Segments } from '@/shared/ui/field/Segments';
import { Select } from '@/shared/ui/field/Select';
import { ClearIcon } from '@/shared/ui/icons/icons';
import { Menu } from '@/shared/ui/overlay/Menu';
import { AddButton } from '@/shared/ui/sheet/AddMenu';
import { ToolBar, ToolMenu } from '@/shared/ui/view/ToolBar';
import { useGalaxyViews } from './context';
import { LIGHT_SCALES } from './light';
import type { Dock, Preset } from './useDock';
import { viewEntries } from './viewEntries';
import styles from './ViewsBar.module.css';

const PRESETS: { value: Preset; label: string; title: string }[] = [
  { value: '1', label: '1', title: '1 view' },
  { value: '2', label: '2', title: '2 views' },
  { value: '4', label: '4', title: '4 views' },
];

// The tools for all the views: the arrangement, the field of the maps, the scale of the light, and
// the observation that the galaxy is seen by
export function ViewsBar({
  dock,
  status,
  onScale,
  onSeenBy,
  onShowAll,
}: {
  dock: Dock;
  // A short message about the views, e.g. that they are being rendered
  status: ReactNode;
  onScale: (scale: Scale) => void;
  onSeenBy: (observation: string | null) => void;
  // Shows all the components again, not one alone
  onShowAll: () => void;
}) {
  const views = useGalaxyViews();
  const { whole, scale, observations, seenBy, isolated } = views;
  const seeBy = (observation: string | null) => {
    if (observation !== null) dock.showObserved();
    onSeenBy(observation);
  };
  return (
    <ToolBar
      end={
        <>
          {whole && <FieldTools whole={whole} />}
          <ToolMenu
            side="end"
            label="How the light is drawn"
            text="Display"
            width={190}
            entries={[
              { section: 'Scale of the light' },
              ...LIGHT_SCALES.map(({ value, label }) => ({
                label,
                current: value === scale,
                onClick: () => onScale(value),
              })),
            ]}
          />
          <span className={styles.seen}>
            <span className={styles.name}>Seen by</span>
            <Select
              label="The observation that sees the galaxy"
              value={seenBy}
              options={[
                { value: null, label: 'No observation' },
                ...observations.map((name) => ({ value: name, label: name })),
              ]}
              onChange={seeBy}
            />
          </span>
        </>
      }
    >
      <span className={styles.name}>Views</span>
      <Segments
        options={PRESETS}
        value={PRESETS.find(({ value }) => Number(value) === dock.count)?.value ?? null}
        onChange={dock.arrange}
        onRepeat={dock.arrange}
        label="A preset of views"
      />
      <Menu
        label="Add a view"
        width={340}
        entries={viewEntries(null, views, dock.add)}
        target={<AddButton what="view" title="Add a view (drag its head to place it)" />}
      />
      {isolated !== null && (
        <Button kind="framed" title="Show all in the views" onClick={onShowAll}>
          {isolated} alone
          <ClearIcon />
        </Button>
      )}
      <span className={styles.status}>{status}</span>
    </ToolBar>
  );
}

// The tools of the field count in pixels of a map of this size, about that of a render
const PIXELS = 384;

// The tools for the field that all the maps show (see MapField). They need the small map of the
// whole galaxy.
function FieldTools({ whole }: { whole: GalaxyPicture }) {
  const zoom = useZoom(PIXELS, PIXELS, 1, useGalaxyViews().zoomOf('sky'));
  const pixelScale = (whole.pixel_scale * whole.size) / PIXELS;
  return (
    <MapField look={{ zoom, frame: frameAbout(whole.centre, pixelScale, [PIXELS, PIXELS]) }} />
  );
}
