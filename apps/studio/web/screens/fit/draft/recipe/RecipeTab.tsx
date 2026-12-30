// The recipe of a new run, a tab of its sheet. It has the datasets that are fitted, the galaxies
// and the lenses of the model, the observations that see it, the likelihood, the fitter, and the
// bootstrap of the errors.
//
// All runs of a fit have the same data and model. Once a fit has a run, these are only shown here,
// and another fit is needed to change them. The fitter and the bootstrap can differ from run to
// run.
//
// The page does not use the words of the file, such as `of` and `use` (see entities/fit/recipe).
import type { SharedChanges } from '@/entities/fit/changedSince';
import type { SetupParam } from '@/entities/fit/groups';
import type { EditedPiece } from '@/features/drafts/useEditedPiece';
import { OptionsContext } from '@/features/options/context';
import type { SetupDescription } from '@/shared/api/contract';
import type { Options } from '@/shared/lib/options';
import { Button } from '@/shared/ui/button/Button';
import { BootstrapSection } from './BootstrapSection';
import { RecipeContext } from './context';
import { DatasetsSection } from './DatasetsSection';
import { FitterSection } from './FitterSection';
import { LikelihoodSection } from './LikelihoodSection';
import { ModelsSection } from './ModelsSection';
import { ObservationsSection } from './ObservationsSection';
import { Changed, RecipeHead } from './RecipeHead';

export function RecipeTab({
  project,
  setup,
  draft: { edit, defs, pieces },
  params,
  description,
  valued,
  galaxies,
  shared,
  onNewFit,
}: {
  project: string;
  setup: Options;
  draft: EditedPiece;
  params: SetupParam[];
  description: SetupDescription | undefined;
  // The pieces that have saved values
  valued: Set<string>;
  // The options of each galaxy of the fit, in the same order. Null while they are read.
  galaxies: (Options | null)[];
  // The run whose data and model the next runs have, and what changed in them since. Null if the
  // fit has no run yet.
  shared: SharedChanges | null;
  // Makes another fit with this recipe and without runs
  onNewFit: () => void;
}) {
  const isFixed = shared !== null;
  return (
    <OptionsContext value={defs ? { defs, pieces } : null}>
      <RecipeContext
        value={{
          project,
          setup,
          edit,
          isFixed,
          defs,
          pieces,
          valued,
          params,
          galaxies,
          description,
        }}
      >
        {shared && (
          <RecipeHead
            title="Same in every run"
            action={<Button onClick={onNewFit}>Change in new fit</Button>}
          >
            {shared.changed.length > 0 && <Changed {...shared} />}
          </RecipeHead>
        )}
        <DatasetsSection />
        <ModelsSection section="galaxies" />
        <ModelsSection section="lenses" />
        <ObservationsSection />
        <LikelihoodSection />
        {shared && <RecipeHead title="Can differ between runs" />}
        {defs && (
          <>
            <FitterSection defs={defs} />
            <BootstrapSection defs={defs} />
          </>
        )}
      </RecipeContext>
    </OptionsContext>
  );
}
