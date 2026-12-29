// The recipe of a new run, a tab of its sheet: its datasets, what it is fitted to; its
// model, the galaxies and the lenses it puts in place and its observations, how the
// model is seen; their likelihood; its fitter; and the bootstrap of its errors.
//
// The runs of a fit are of the same data and model: once it has one, these are only
// read here, and changed in a new fit; the fitter and the bootstrap can differ. The
// words of the setups (of:, use:) stay in the file (see entities/fit/recipe).
import type { SharedChanges } from '@/entities/fit/changedSince';
import type { SetupParam } from '@/entities/fit/groups';
import type { Options } from '@/entities/library/schema';
import type { EditedBlock } from '@/features/drafts/useEditedBlock';
import { OptionsContext } from '@/features/options/context';
import type { SetupDescription } from '@/shared/api/contract';
import { Button } from '@/shared/ui/button/Button';
import { BootstrapBlock } from './BootstrapBlock';
import { RecipeContext } from './context';
import { DatasetsBlock } from './DatasetsBlock';
import { FitterBlock } from './FitterBlock';
import { ItemsBlock } from './ItemsBlock';
import { LikelihoodBlock } from './LikelihoodBlock';
import { ObservationsBlock } from './ObservationsBlock';
import { Changed, RecipeHead } from './RecipeHead';

export function RecipeTab({
  project,
  setup,
  draft: { edit, defs, blocks },
  params,
  description,
  valued,
  galaxies,
  shared,
  onNewFit,
}: {
  project: string;
  setup: Options;
  draft: EditedBlock;
  params: SetupParam[];
  description: SetupDescription | undefined;
  // The pieces that have values saved
  valued: Set<string>;
  // The options of each galaxy of the fit, in its order; null: not read yet
  galaxies: (Options | null)[];
  // The run whose data and model the next ones have, and what changed in them since;
  // null: the fit has no run yet
  shared: SharedChanges | null;
  // Makes a fit of this recipe, without runs
  onNewFit: () => void;
}) {
  const isFixed = shared !== null;
  return (
    <OptionsContext value={defs ? { defs, blocks } : null}>
      <RecipeContext
        value={{
          project,
          setup,
          edit,
          isFixed,
          defs,
          blocks,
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
        <DatasetsBlock />
        <ItemsBlock section="galaxies" />
        <ItemsBlock section="lenses" />
        <ObservationsBlock />
        <LikelihoodBlock />
        {shared && <RecipeHead title="Can differ between runs" />}
        {defs && (
          <>
            <FitterBlock defs={defs} />
            <BootstrapBlock defs={defs} />
          </>
        )}
      </RecipeContext>
    </OptionsContext>
  );
}
