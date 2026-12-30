import type { IDockviewPanelProps } from 'dockview-react';
import { coloursOf } from '@/entities/galaxy/colours';
import { componentsOf } from '@/entities/galaxy/components';
import { massCurves } from '@/entities/galaxy/curves';
import { CurvePlot } from '@/shared/plot/CurvePlot';
import { Empty } from '@/shared/ui/state/Empty';
import { entryOf, shownOf, type Content } from './content';
import { useGalaxyViews } from './context';
import { ExtraView } from './ExtraView';
import { KeptView } from './KeptView';
import { PaneScope } from './paneTools';
import { Profiles } from './Profiles';
import { PVView } from './PVView';
import { SeenView } from './Seen';
import { SlicesView } from './SlicesView';
import styles from './ViewBody.module.css';
import { FLAT } from './viewEntries';
import { RenderMap } from './Viewer';
import { VolumeView } from './VolumeView';

// The body of a view: what it shows
export function ViewBody({ params, api }: IDockviewPanelProps<{ view: Content }>) {
  const { seenBy } = useGalaxyViews();
  return (
    <PaneScope pane={api.id}>
      <div className={styles.body}>
        <Drawn content={shownOf(params.view, seenBy)} />
      </div>
    </PaneScope>
  );
}

function Drawn({ content }: { content: Content }) {
  const views = useGalaxyViews();
  const { galaxy, curves, rings } = views;
  const colours = coloursOf(views.components);
  const massColours = coloursOf(views.mass);
  // Of a galaxy of mass alone there are curves only
  const ofLight = content.kind !== 'profiles' && content.kind !== 'mass';
  if (ofLight && componentsOf(galaxy.content).length === 0)
    return <Empty>No components, no light</Empty>;
  switch (content.kind) {
    case 'seen':
      return (
        views.seenBy && <SeenView key={views.seenBy} galaxy={galaxy} observation={views.seenBy} />
      );
    case 'map':
      if (content.orientation === 'edge-on' && views.isFlat) return <Empty>{FLAT}</Empty>;
      return (
        <RenderMap
          galaxy={galaxy}
          orientation={content.orientation}
          quantity={content.quantity}
          isolated={views.isolated}
          scale={views.scale}
          zoom={views.zoomOf(content.orientation)}
          kpcPerArcsec={views.kpcPerArcsec}
        />
      );
    case 'profiles':
      return (
        <KeptView answer={curves}>
          {(drawn) => (
            <Profiles
              drawn={drawn}
              quantity={content.quantity}
              options={galaxy.content}
              colours={colours}
              massColours={massColours}
              rings={rings}
            />
          )}
        </KeptView>
      );
    case 'mass':
      return (
        <KeptView answer={curves}>
          {(drawn) => (
            <CurvePlot
              curves={massCurves(drawn.curves, colours, massColours)}
              radius={drawn.radii}
              rings={rings}
              unit="km/s"
              empty="No mass"
            />
          )}
        </KeptView>
      );
    case 'slices':
      return <SlicesView />;
    case '3d':
      return <VolumeView />;
    case 'pv':
      return <PVView axis={content.axis} />;
    case 'extra':
      return <ExtraView key={entryOf(content)} of={content} />;
  }
}
