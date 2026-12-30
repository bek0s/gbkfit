import { useEvaluation } from '@/entities/evaluation/queries';
import type { RunModel } from '@/shared/api/contract';
import { observationShown, type FitLook } from './look';
import { ObservedBoard } from './ObservedBoard';
import { ofDraft, type DraftShown } from './ofDraft';
import { hasBestFit, ofRun, type RunShown } from './ofRun';

// The pictures of a fit. For a new run, they show its model at the start values against the data.
// For a run that is shown, they show its best fit. Both are in the same board, so its view stays
// the same from one to the other.
export function FitBoard({
  look,
  draft,
  shown,
}: {
  look: FitLook;
  draft: DraftShown;
  shown: RunShown | null;
}) {
  const observations = shown ? observationsOf(shown, draft) : [];
  const of: RunModel | null =
    shown && hasBestFit(shown.run)
      ? {
          kind: 'run',
          run_id: shown.run.entry.id,
          observation_index: observationShown(look, observations.length),
          part: null,
        }
      : null;
  const evaluated = useEvaluation(of);
  const pictured = shown
    ? ofRun(shown, look, { of, evaluated, observations })
    : ofDraft(draft, look);
  return <ObservedBoard look={look} {...pictured} />;
}

// The observations of a run. While they are read, they are those of the fit, as its runs have the
// same. A run without a result has none.
function observationsOf({ run }: RunShown, draft: DraftShown) {
  if (!hasBestFit(run) && !run.isReading) return [];
  return run.observations.length > 0 ? run.observations : draft.observations;
}
