import type { SetupParam } from '@/entities/fit/groups';
import { useSetupCurves } from '@/entities/fit/queries';
import { componentName, componentsOf } from '@/entities/galaxy/components';
import type { ComponentTypes } from '@/entities/galaxy/parts';
import { useLibrary } from '@/entities/library/queries';
import type { Options } from '@/entities/library/schema';
import { errorText } from '@/entities/parameter/errorText';
import { useRunCurves } from '@/entities/run/queries';
import { plotsOf, type CurvesOf } from '@/features/board/fitCurves';
import { CurvesView } from '@/features/board/views/CurvesView';
import type { AnyRun, SetupCurves, SetupDraft } from '@/shared/api/contract';
import { useLastAnswer, type LastAnswer } from '@/shared/lib/useLast';
import { Failure } from '@/shared/ui/state/Note';
import { ToolMenu } from '@/shared/ui/view/ToolBar';
import { galaxyShown, type FitLook } from './look';

interface CurvesProps {
  look: FitLook;
  // Their options
  galaxies: Options[];
  // Its parameters, of a new run, whose values can be wrong
  params?: SetupParam[];
  // What the table of the curves is named after
  name: string;
}

// The curves of a new run, at its start values
export function DraftCurves({ setup, ...props }: CurvesProps & { setup: SetupDraft }) {
  const galaxyIndex = galaxyShown(props.look, props.galaxies.length);
  return (
    <Curves
      {...props}
      answer={useLastAnswer(useSetupCurves({ ...setup, galaxy_index: galaxyIndex }))}
    />
  );
}

// The curves of the best fit of a run
export function RunCurves({ run, ...props }: CurvesProps & { run: AnyRun }) {
  const galaxyIndex = galaxyShown(props.look, props.galaxies.length);
  const [{ data, error }] = useRunCurves([run], galaxyIndex);
  return <Curves {...props} answer={{ data, error, isStale: error !== null }} />;
}

// The curves along the radius of one galaxy of a fit, or of one component of it
function Curves({
  look,
  galaxies,
  params = [],
  name,
  answer: { data: curves, error, isStale },
}: CurvesProps & { answer: LastAnswer<SetupCurves> }) {
  const choices = choicesOf(galaxies, useLibrary().data?.component_types);
  const label = (of: CurvesOf) => labelOf(of, galaxies);
  const chosen = choices.find(
    ({ galaxyIndex, component }) =>
      galaxyIndex === look.curves.galaxyIndex && component === look.curves.component,
  ) ?? { galaxyIndex: 0, component: null };
  const options = galaxies[chosen.galaxyIndex];
  const why = error && errorText(error, params);
  const isChosen = choices.length > 1;
  return (
    <CurvesView
      plots={curves && options ? plotsOf(curves, chosen.component, options) : []}
      radius={curves?.radii ?? []}
      name={[name, 'curves', ...(isChosen ? [label(chosen)] : [])].join('-')}
      alerts={curves && why ? [why] : []}
      isStale={isStale}
      empty={
        why ? (
          <Failure>{why}</Failure>
        ) : curves ? (
          'No curves along the radius'
        ) : (
          'Reading the curves…'
        )
      }
    >
      {isChosen && (
        <ToolMenu
          label="What the curves are of"
          text={label(chosen)}
          entries={choices.map((of) => ({
            label: label(of),
            current: of === chosen,
            onClick: () => look.onLook({ curves: of }),
          }))}
        />
      )}
    </CurvesView>
  );
}

// Each galaxy, and each component of one that has several, but dust, which does not move
const choicesOf = (galaxies: Options[], types: ComponentTypes | undefined): CurvesOf[] =>
  galaxies.flatMap((options, galaxyIndex) => {
    const moving = componentsOf(options)
      .filter(({ type }) => types?.[String(type)]?.role !== 'dust')
      .map(componentName);
    return [null, ...(moving.length > 1 ? moving : [])].map((component) => ({
      galaxyIndex,
      component,
    }));
  });

function labelOf({ galaxyIndex, component }: CurvesOf, galaxies: Options[]): string {
  const name = galaxies[galaxyIndex]?.name;
  const ofGalaxy = typeof name === 'string' ? name : 'Whole galaxy';
  if (component === null) return ofGalaxy;
  return galaxies.length > 1 ? `${ofGalaxy}.${component}` : component;
}
