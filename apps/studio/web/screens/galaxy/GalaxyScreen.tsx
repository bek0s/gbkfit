// The screen of a galaxy: its sheet, the model (the galaxy as a whole, its
// components and its mass, see Model), beside its picture, the views (its
// maps or its cube, and its curves, see Viewer). Its options and the
// values of its parameters (the params block of the same name) are edited
// as one draft, with undo and redo, and saved together (see
// useGalaxyDraft.ts).
//
// Keys: Ctrl+Z undoes, Ctrl+Shift+Z (or Ctrl+Y) redoes, Ctrl+S saves.
import { useDebouncedValue } from '@mantine/hooks';
import { useMemo, useState } from 'react';
import { partsOf } from '@/entities/galaxy/colours';
import { componentName, componentsOf, ringRadii } from '@/entities/galaxy/components';
import { kpcPerArcsecOf } from '@/entities/galaxy/distance';
import { useLibrary } from '@/entities/library/queries';
import { asList, type Options } from '@/entities/library/schema';
import { forRender } from '@/entities/parameter/params';
import { useProjectPath } from '@/entities/project/place';
import { useProject } from '@/entities/project/queries';
import { useBlockHead } from '@/features/blocks/BlockMenu';
import { ScreenHead } from '@/features/blocks/ScreenHead';
import { RenderLabel, useGalaxyCurves, useGalaxyValuesCheck } from '@/shared/api/queries';
import { ofWorkspace } from '@/shared/api/workspace';
import type { Problem } from '@/shared/lib/problems';
import { useRemembered } from '@/shared/lib/remember';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { Waiting } from '@/shared/ui/state/Waiting';
import { ScreenFrame, ScreenState } from '@/shared/ui/view/ScreenFrame';
import { Tabs } from '@/shared/ui/view/Tabs';
import styles from './GalaxyScreen.module.css';
import { Model } from './sheet/GalaxySheet';
import { Params } from './sheet/Params';
import { useGalaxyDraft } from './useGalaxyDraft';
import { Views } from './views/Views';

// The field of the view: this times the largest radius of the galaxy, as
// the server renders it (its half-width, arcsec)
const MARGIN = 1.15;

export function GalaxyScreen({ name }: { name: string }) {
  // (its renders are of it, in the Activity drawer)
  return (
    <RenderLabel.Provider value={name}>
      <GalaxyPage name={name} />
    </RenderLabel.Provider>
  );
}

function GalaxyPage({ name }: { name: string }) {
  const project = useProjectPath();
  // (what sees it, remembered for it; the observations of the project)
  const [seenBy, setSeenBy] = useRemembered<string | null>(
    ofWorkspace(`seen-by:${project}/${name}`),
    null,
  );
  const observations = useProject(project).data?.names.observations ?? [];
  const draft = useGalaxyDraft(project, name);
  const head = useBlockHead(project, 'galaxies', name);
  // (the pieces of the sheet unfolded, by their keys (see Model), in the
  // order they were, remembered for the galaxy (none yet: its first
  // component); the component shown alone in the views)
  const [unfolded, setUnfolded] = useRemembered<string[] | null>(
    ofWorkspace(`galaxy-pieces:${project}/${name}`),
    null,
  );
  const [isolated, setIsolated] = useState<string | null>(null);
  // (the tab of the sheet: the model, or the list of the parameters)
  const [tab, setTab] = useRemembered<'model' | 'params'>('galaxy-sheet-tab', 'model');
  const types = useLibrary().data?.component_types;
  const options = useMemo(() => draft.value?.options ?? {}, [draft.value]);
  const components = componentsOf(options);
  const parts = partsOf(options);
  const colours = parts.components.map((part) => part.colour);

  // (the picture is all of the state the library described last, as it
  // settles: see the draft)
  const [drawn] = useDebouncedValue(draft.drawn, 60);
  const drawnComponents = componentsOf(drawn?.options ?? {});
  const drawnParts = partsOf(drawn?.options ?? {});
  // (a galaxy is something to show with components or mass: of mass alone,
  // its curves, as a rotation curve is fitted)
  const something = (galaxy: Options) =>
    componentsOf(galaxy).length > 0 || asList(galaxy.mass).length > 0;
  const drawnProperties = useMemo(
    () => (drawn ? forRender(drawn.properties, drawn.params) : {}),
    [drawn],
  );
  // (what the picture shows; and the scales of its mass, at its values)
  const pictured =
    drawn && something(options) && something(drawn.options) ? drawn.options : undefined;
  const masses = useGalaxyCurves(project, pictured, drawnProperties).data?.masses ?? [];
  const names = components.map((c, i) => componentName(c, i));
  const open = unfolded ?? names.slice(0, 1);

  // (the problems the library finds, of the options and of them at the
  // values of the parameters, as people read them, and its failure to
  // describe the galaxy, if it fails)
  const [settled] = useDebouncedValue(drawnProperties, 300);
  const ofValues = useGalaxyValuesCheck(project, drawn?.options, settled).data;
  const problems = useMemo<Problem[]>(
    () => [
      ...draft.problems,
      ...(ofValues ?? []),
      ...(draft.describeError
        ? [{ severity: 'error' as const, path: [], message: draft.describeError.message }]
        : []),
    ],
    [draft.problems, ofValues, draft.describeError],
  );

  // The field of the view (half its width, arcsec), for the reach of the
  // sliders of lengths and positions
  const radii = components.flatMap((c) =>
    typeof c.rmax === 'number' ? [c.rmax] : ringRadii(c.rnodes).slice(-1),
  );
  const field = Math.max(...radii, 0) * MARGIN || 20;

  // (the rings of the component unfolded last, marked on the profiles)
  const last = open.filter((key) => names.includes(key)).at(-1);
  const ringed = drawnComponents.find((c, i) => componentName(c, i) === last);
  const rings = ringed ? ringRadii(ringed.rnodes) : null;

  return (
    <ProblemsProvider problems={problems}>
      <ScreenFrame>
        <ScreenHead title={head.title} saving={draft} menu={head.menu} />
        <ScreenState error={draft.error?.message} />
        {!draft.isRead ? (
          !draft.error && <Waiting className={styles.waiting} />
        ) : (
          <SheetLayout
            sheet={
              <Sheet
                label="The galaxy"
                head={
                  <Tabs
                    label="Its options"
                    items={[
                      { value: 'model', label: 'Model' },
                      {
                        value: 'params',
                        label: 'Parameters',
                        count: draft.isReading ? undefined : draft.params.length,
                      },
                    ]}
                    value={tab}
                    onChange={setTab}
                  />
                }
              >
                {tab === 'model' ? (
                  <Model
                    draft={draft}
                    project={project}
                    galaxy={name}
                    field={field}
                    masses={masses}
                    colours={colours}
                    massColours={parts.mass.map((part) => part.colour)}
                    open={open}
                    onOpen={(change) => setUnfolded((o) => change(o ?? names.slice(0, 1)))}
                    isolated={isolated}
                    onIsolate={setIsolated}
                  />
                ) : (
                  <Params
                    draft={draft}
                    field={field}
                    masses={masses}
                    colours={colours}
                    types={types}
                    defs={draft.defs}
                  />
                )}
              </Sheet>
            }
            picture={
              <Views
                project={project}
                seenBy={seenBy}
                onSeenBy={setSeenBy}
                observations={observations}
                galaxy={pictured}
                why={!something(options) ? 'empty' : draft.failing ? 'problems' : 'waiting'}
                properties={drawnProperties}
                components={drawnParts.components}
                mass={drawnParts.mass}
                isolated={isolated}
                onShowAll={() => setIsolated(null)}
                kpcPerArcsec={drawn ? kpcPerArcsecOf(drawn) : null}
                rings={rings}
              />
            }
          />
        )}
      </ScreenFrame>
    </ProblemsProvider>
  );
}
