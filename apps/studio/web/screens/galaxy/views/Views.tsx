// The picture of a galaxy: any number of views, in an arrangement that the user chooses (see
// useDock). A view shows the galaxy through an observation, the galaxy itself, or an extra output
// of the library (see viewEntries). One row of tools above the views serves all of them.
import { useElementSize } from '@mantine/hooks';
import { useIsFetching } from '@tanstack/react-query';
import { DockviewReact } from 'dockview-react';
import { useState } from 'react';
import { componentsOf } from '@/entities/galaxy/components';
import { useGalaxyMaps, type GalaxyToDraw } from '@/entities/galaxy/queries';
import { useLibrary } from '@/entities/library/queries';
import { useLastAnswer } from '@/shared/lib/useLast';
import type { Scale } from '@/shared/map/scale';
import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import { Waiting } from '@/shared/ui/state/Waiting';
import { BeforeError } from '@/shared/ui/view/FigureTitle';
import { Picture } from '@/shared/ui/view/Picture';
import { ViewsContext, type ViewsScope } from './context';
import { PaneToolsProvider } from './paneTools';
import { useDock } from './useDock';
import { useField } from './useField';
import { ViewBody } from './ViewBody';
import { ViewHead } from './ViewHead';
import styles from './Views.module.css';
import { ViewsBar } from './ViewsBar';

// In a picture narrower than this, in px, the views are one under the other
const NARROW = 560;

// The least height of a view in a narrow picture, in px
const LEAST_HEIGHT = 300;

const THEME = { name: 'studio', className: styles.theme, gap: 8 };

interface ViewsProps extends Pick<
  ViewsScope,
  | 'params'
  | 'components'
  | 'mass'
  | 'isolated'
  | 'observations'
  | 'seenBy'
  | 'kpcPerArcsec'
  | 'rings'
  | 'curves'
> {
  galaxy: GalaxyToDraw | undefined;
  // Why there is no galaxy to draw. With 'problems', `galaxy` can still be an earlier one.
  why: 'empty' | 'problems' | 'waiting';
  onSeenBy: (observation: string | null) => void;
  // Shows all the components again, not one alone
  onShowAll: () => void;
}

export function Views({ galaxy, why, onSeenBy, onShowAll, ...given }: ViewsProps) {
  const { data: whole } = useLastAnswer(
    useGalaxyMaps(galaxy ? { ...galaxy, view: 'sky', size: 64 } : null),
  );
  const types = useLibrary().data?.component_types;
  const [scale, setScale] = useState<Scale>('sqrt');
  const zoomOf = useField();
  const { ref: frame, width } = useElementSize();
  const isNarrow = width > 0 && width < NARROW;
  const kinds = componentsOf(galaxy?.content ?? {}).map(({ type }) => types?.[String(type)]);
  const isFlat = galaxy !== undefined && !kinds.some((kind) => kind?.has_height);
  const dock = useDock({ isFlat, isNarrow });
  const isRendering = useIsFetching({ predicate: ({ queryKey: [what] }) => DRAWN.has(what) }) > 0;
  if (galaxy === undefined)
    return (
      <Picture label="The views" className={styles.views}>
        {why === 'waiting' ? (
          <Waiting className={styles.waiting} />
        ) : (
          <Empty>
            {why === 'empty' ? 'No components yet' : <Failure>The galaxy has an error</Failure>}
          </Empty>
        )}
      </Picture>
    );
  const scope: ViewsScope = {
    ...given,
    galaxy,
    seenBy:
      given.seenBy !== null && given.observations.includes(given.seenBy) ? given.seenBy : null,
    isDusty: kinds.some((kind) => kind?.role === 'dust'),
    isFlat,
    hasDepth: kinds.some((kind) => kind?.has_depth),
    whole,
    scale,
    zoomOf,
    layoutKey: dock.layoutKey,
  };
  return (
    <ViewsContext value={scope}>
      <Picture label="The views" className={styles.views} stale={why === 'problems'}>
        <ViewsBar
          dock={dock}
          status={
            why === 'problems' ? (
              <BeforeError why="The galaxy has an error" />
            ) : (
              isRendering && 'Rendering…'
            )
          }
          onScale={setScale}
          onSeenBy={onSeenBy}
          onShowAll={onShowAll}
        />
        {/* The frame has the margin, because Dockview fits the views into the whole size of the
            dock. In a narrow picture the frame scrolls. */}
        <div className={styles.frame} ref={frame}>
          {width > 0 && (
            <PaneToolsProvider>
              <div
                className={styles.dock}
                style={isNarrow ? { minHeight: dock.count * LEAST_HEIGHT } : undefined}
              >
                <DockviewReact
                  key={dock.layoutKey}
                  theme={THEME}
                  components={PANES}
                  defaultTabComponent={ViewHead}
                  singleTabMode="fullwidth"
                  onReady={dock.onReady}
                />
              </div>
            </PaneToolsProvider>
          )}
        </div>
      </Picture>
    </ViewsContext>
  );
}

const PANES = { view: ViewBody };

// The first words of the keys of the queries that the views make
const DRAWN = new Set<unknown>(['draft', 'evaluation', 'view-of']);
