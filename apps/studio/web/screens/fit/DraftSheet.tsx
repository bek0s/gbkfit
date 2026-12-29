// The sheet of a new run of a fit: its parameters (see FitParams) and its
// recipe (see RecipeTab), a tab each; and at its foot, how many of its
// parameters the fit frees and where it starts, or why it cannot run, with
// where it runs and what runs it (see DraftFoot).
import { useCallback } from 'react';
import type { useSetupDescription } from '../../api/queries';
import { useProblemReveal } from '../../components/Problems';
import { useRemembered } from '../../components/remember';
import { Sheet } from '../../components/ui/sheet';
import { Tabs } from '../../components/ui/views';
import type { EditedBlock } from '../editing';
import { DraftFoot, type Running } from './DraftFoot';
import { FitParams } from './FitParams';
import { RecipeTab, useItemOptions, type SetupParam } from './RecipeTab';
import type { Options } from './recipe';
import type { SharedChanges } from './Runs';

export function DraftSheet({
  project,
  name,
  setup,
  draft,
  params,
  description,
  isDescribed,
  shared,
  running,
  onNewFit,
}: {
  project: string;
  // (of the fit)
  name: string;
  setup: Options;
  draft: EditedBlock;
  params: SetupParam[];
  // (as the library last described the recipe, and whether that is of the
  // recipe as it is)
  description: ReturnType<typeof useSetupDescription>['data'];
  isDescribed: boolean;
  shared: SharedChanges | null;
  running: Running;
  onNewFit: () => void;
}) {
  const [tab, setTab] = useRemembered<'params' | 'recipe'>('fit-draft-tab', 'params');
  useProblemReveal(useCallback((at) => setTab(at[0] === 'params' ? 'params' : 'recipe'), [setTab]));
  // (the pieces that have values, params/<piece>, by the Studio's
  // convention)
  const valued = new Set(draft.blocks.params ?? []);
  const galaxies = useItemOptions(project, setup, 'galaxies');
  return (
    <Sheet
      label="The new run"
      head={
        <Tabs
          label="What of the new run"
          items={[
            { value: 'params', label: 'Parameters' },
            { value: 'recipe', label: 'Recipe' },
          ]}
          value={tab}
          onChange={setTab}
        />
      }
      foot={
        <DraftFoot
          project={project}
          name={name}
          path={draft.path}
          setup={setup}
          params={params}
          shared={shared}
          onDriver={(driver) => draft.edit((s) => ({ ...s, driver }))}
          {...running}
        />
      }
    >
      {tab === 'params' ? (
        <FitParams
          project={project}
          path={draft.path}
          setup={setup}
          draft={draft}
          params={params}
          isDescribed={isDescribed}
          isReading={running.isPending}
          valued={valued}
          galaxies={galaxies}
          derived={description?.derived}
          jointPriors={description?.joint_priors}
          defs={draft.defs}
        />
      ) : (
        <RecipeTab
          project={project}
          setup={setup}
          draft={draft}
          params={params}
          description={description}
          valued={valued}
          galaxies={galaxies}
          shared={shared}
          onNewFit={onNewFit}
        />
      )}
    </Sheet>
  );
}
