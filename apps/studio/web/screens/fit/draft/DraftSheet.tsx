// The sheet of a new run of a fit: its parameters (see FitParams) and its
// recipe (see RecipeTab), a tab each; and at its foot, how many of its
// parameters the fit frees and where it starts, or why it cannot run, with
// where it runs and what runs it (see DraftFoot).
import { useCallback } from 'react';
import type { SharedChanges } from '@/entities/fit/changedSince';
import type { SetupParam } from '@/entities/fit/groups';
import { useItemOptions } from '@/entities/fit/useItemOptions';
import type { Options } from '@/entities/library/schema';
import { reachOf } from '@/entities/observation/reach';
import type { EditedBlock } from '@/features/drafts/useEditedBlock';
import type { SetupDescription } from '@/shared/api/contract';
import { useRemembered } from '@/shared/lib/remember';
import { Sheet } from '@/shared/ui/sheet/Sheet';
import { useProblemReveal } from '@/shared/ui/state/ProblemsProvider';
import { Tabs } from '@/shared/ui/view/Tabs';
import { DraftFoot, type Running } from './DraftFoot';
import { FitParams } from './FitParams';
import { RecipeTab } from './recipe/RecipeTab';

export function DraftSheet({
  project,
  name,
  setup,
  draft,
  params,
  description,
  isDescribed,
  startChi2,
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
  description: SetupDescription | undefined;
  isDescribed: boolean;
  startChi2: number | null;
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
          setup={setup}
          params={params}
          startChi2={startChi2}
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
          reach={reachOf(description?.observations ?? [])}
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
