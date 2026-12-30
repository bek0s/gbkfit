// The screen of a galaxy: the sheet of its model beside the picture of its views. The options of
// the galaxy and the values of its parameters are one draft (see useGalaxyDraft). They are saved
// together, and undone together.
//
// Keys: Ctrl+Z undoes, Ctrl+Shift+Z or Ctrl+Y redoes, Ctrl+S saves.
import { useMemo, useState } from 'react';
import { partsOf } from '@/entities/galaxy/colours';
import { componentName, componentsOf } from '@/entities/galaxy/components';
import {
  useGalaxyCurves,
  useGalaxyValuesDescription,
  type GalaxyToDraw,
} from '@/entities/galaxy/queries';
import { useProjectPath } from '@/entities/location/pageLocation';
import { valueProblems } from '@/entities/parameter/errorText';
import { forRender } from '@/entities/parameter/setting';
import { useProject } from '@/entities/project/queries';
import { useOpenParts } from '@/features/parts/useOpenParts';
import { usePieceHead } from '@/features/pieces/PieceMenu';
import { ScreenHead } from '@/features/pieces/ScreenHead';
import { ofWorkspace } from '@/shared/api/workspace';
import { asList, type Options } from '@/shared/lib/options';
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

// The server renders a galaxy in a field whose half-width is this times the largest radius
const MARGIN = 1.15;

export function GalaxyScreen({ name }: { name: string }) {
  const project = useProjectPath();
  // The observation chosen under "Seen by". The browser remembers it for each galaxy.
  const [seenBy, setSeenBy] = useRemembered<string | null>(
    ofWorkspace(`seen-by:${project}/${name}`),
    null,
  );
  const observations = useProject(project).data?.names.observations ?? [];
  const draft = useGalaxyDraft(project, name);
  const head = usePieceHead(project, 'galaxies', name);
  // The component that the views show alone; null for all of them
  const [isolated, setIsolated] = useState<string | null>(null);
  const options = useMemo(() => draft.value?.options ?? {}, [draft.value]);
  const components = componentsOf(options);

  // The picture shows the last state that the library has described, not the state of the sheet
  const { drawn } = draft;
  const drawnComponents = componentsOf(drawn?.options ?? {});
  const drawnParts = partsOf(drawn?.options ?? {});
  // A galaxy with mass and no components still has curves to show, as in a fit of a rotation curve
  const something = (galaxy: Options) =>
    componentsOf(galaxy).length > 0 || asList(galaxy.mass).length > 0;
  const drawnProperties = useMemo(
    () => (drawn ? forRender(drawn.properties, drawn.params) : {}),
    [drawn],
  );
  // The galaxy that the views draw
  const content =
    drawn && something(options) && something(drawn.options) ? drawn.options : undefined;
  const pictured = useMemo<GalaxyToDraw | undefined>(
    () => content && { project, content, values: drawnProperties, title: name },
    [project, content, drawnProperties, name],
  );
  const curves = useLastAnswer(useGalaxyCurves(pictured ?? null));
  const masses = (curves.error ? undefined : curves.data?.mass_scales) ?? [];
  // The length of an arcsec at the galaxy. The curves have it at the values of the parameters.
  // Until they are drawn, the options alone give it. The curves can be those of an earlier galaxy,
  // which had a distance that was removed since.
  const kpcPerArcsec = options?.distance
    ? (curves.data?.kpc_per_arcsec ?? draft.kpcPerArcsec)
    : null;
  const names = components.map((c, i) => componentName(c, i));
  const open = useOpenParts('galaxy', name, names[0]);

  // The problems of the options, those that appear only at the values of the parameters, and the
  // values with which the galaxy cannot be drawn
  const settled = useSettled(drawn && drawnProperties, 300);
  const { problems: ofValues } = useGalaxyValuesDescription(
    drawn && settled ? { project, content: drawn.options, values: settled } : null,
  );
  const problems = useMemo(
    () => [...draft.problems, ...ofValues, ...valueProblems(curves.error, draft.params)],
    [draft.problems, draft.params, ofValues, curves.error],
  );

  // The half-width of the field, in arcsec. The sliders of lengths and positions reach this far.
  const radii = components.flatMap((c, i) =>
    typeof c.rmax === 'number' ? [c.rmax] : (draft.nodeRadii[i]?.slice(-1) ?? []),
  );
  const field = Math.max(...radii, 0) * MARGIN || 20;

  // The profiles mark the rings of the component that was unfolded last
  const last = open.keys.filter((key) => names.includes(key)).at(-1);
  const ringed = drawnComponents.findIndex((c, i) => componentName(c, i) === last);
  const rings = draft.nodeRadii[ringed] ?? null;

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
                kpcPerArcsec={kpcPerArcsec}
                open={open}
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
                kpcPerArcsec={kpcPerArcsec}
                rings={rings}
              />
            }
          />
        )}
      </ScreenFrame>
    </ProblemsProvider>
  );
}
