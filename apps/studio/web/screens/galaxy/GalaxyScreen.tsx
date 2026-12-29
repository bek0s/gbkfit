// The screen of a galaxy: its sheet, the model (the galaxy as a whole, its
// components and its mass, see Model), beside its picture, the views (its
// maps or its cube, and its curves, see Views). Its options and the
// values of its parameters (the params block of the same name) are edited
// as one draft, with undo and redo, and saved together (see
// useGalaxyDraft.ts).
//
// Keys: Ctrl+Z undoes, Ctrl+Shift+Z (or Ctrl+Y) redoes, Ctrl+S saves.
import { useMemo, useState } from 'react';
import { partsOf } from '@/entities/galaxy/colours';
import { componentName, componentsOf, ringRadii } from '@/entities/galaxy/components';
import { kpcPerArcsecOf } from '@/entities/galaxy/distance';
import {
  useGalaxyCurves,
  useGalaxyValuesDescription,
  type GalaxyToDraw,
} from '@/entities/galaxy/queries';
import { asList, type Options } from '@/entities/library/schema';
import { forRender } from '@/entities/parameter/setting';
import { useProjectPath } from '@/entities/project/place';
import { useProject } from '@/entities/project/queries';
import { useBlockHead } from '@/features/blocks/BlockMenu';
import { ScreenHead } from '@/features/blocks/ScreenHead';
import { ofWorkspace } from '@/shared/api/workspace';
import type { Problem } from '@/shared/lib/problems';
import { useRemembered } from '@/shared/lib/remember';
import { useLastAnswer } from '@/shared/lib/useLast';
import { useSettled } from '@/shared/ui/hooks/useSettled';
import { SheetLayout } from '@/shared/ui/sheet/Sheet';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { Waiting } from '@/shared/ui/state/Waiting';
import { ScreenFrame, ScreenState } from '@/shared/ui/view/ScreenFrame';
import styles from './GalaxyScreen.module.css';
import { GalaxySheet } from './sheet/GalaxySheet';
import { useGalaxyDraft } from './useGalaxyDraft';
import { Views } from './views/Views';

// The field of the view: this times the largest radius of the galaxy, as
// the server renders it (its half-width, arcsec)
const MARGIN = 1.15;

export function GalaxyScreen({ name }: { name: string }) {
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
  const options = useMemo(() => draft.value?.options ?? {}, [draft.value]);
  const components = componentsOf(options);

  // (the picture is all of the state the library described last: see the
  // draft)
  const { drawn } = draft;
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
  const content =
    drawn && something(options) && something(drawn.options) ? drawn.options : undefined;
  const pictured = useMemo<GalaxyToDraw | undefined>(
    () => content && { project, content, values: drawnProperties, title: name },
    [project, content, drawnProperties, name],
  );
  const curves = useLastAnswer(useGalaxyCurves(pictured ?? null));
  const masses = (curves.error ? undefined : curves.data?.mass_scales) ?? [];
  const names = components.map((c, i) => componentName(c, i));
  const open = unfolded ?? names.slice(0, 1);

  // (the problems the library finds, of the options and of them at the
  // values of the parameters, as people read them, and its failure to
  // describe the galaxy, if it fails)
  const settled = useSettled(drawn && drawnProperties, 300);
  const ofValues = useGalaxyValuesDescription(
    drawn && settled ? { project, content: drawn.options, values: settled } : null,
  ).data?.problems;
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
              <GalaxySheet
                project={project}
                name={name}
                draft={draft}
                field={field}
                masses={masses}
                open={open}
                onOpen={(change) => setUnfolded((o) => change(o ?? names.slice(0, 1)))}
                isolated={isolated}
                onIsolate={setIsolated}
              />
            }
            picture={
              <Views
                seenBy={seenBy}
                onSeenBy={setSeenBy}
                observations={observations}
                galaxy={pictured}
                params={draft.params}
                curves={curves}
                why={!something(options) ? 'empty' : draft.failing ? 'problems' : 'waiting'}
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
