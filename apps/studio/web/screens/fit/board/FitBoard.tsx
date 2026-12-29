import { useEvaluation } from '@/entities/evaluation/queries';
import type { RunModel } from '@/shared/api/contract';
import { observationShown, type FitLook } from './look';
import { ObservedBoard } from './ObservedBoard';
import { ofDraft, type DraftShown } from './ofDraft';
import { hasBestFit, ofRun, type RunShown } from './ofRun';

// The pictures of a fit: of a new run, its model at the start values against its data; of a
// run, if one is shown, its best fit. It is one board, whose views stay as the user goes from
// one to the other.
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

// The observations of a run: until they are read, those of the fit, which its runs share. None
// of one without a result.
function observationsOf({ run }: RunShown, draft: DraftShown) {
  if (!hasBestFit(run) && !run.isReading) return [];
  return run.observations.length > 0 ? run.observations : draft.observations;
}
