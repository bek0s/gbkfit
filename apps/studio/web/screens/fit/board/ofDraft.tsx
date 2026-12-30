import type { Evaluated } from '@/entities/evaluation/queries';
import type { SetupParam } from '@/entities/fit/groups';
import type { SetupModel } from '@/shared/api/contract';
import type { LiveQueryResult } from '@/shared/api/live';
import type { Options } from '@/shared/lib/options';
import { Failure } from '@/shared/ui/state/Note';
import { useProblemList } from '@/shared/ui/state/ProblemsProvider';
import type { PictureText } from '@/shared/ui/view/ViewTabs';
import { DraftCurves } from './FitCurves';
import type { FitLook } from './look';
import type { FitObservation, Pictured } from './ObservedBoard';

// The new run of a fit, as the board shows it
export interface DraftShown {
  // The model that is evaluated, with the observation that is shown. Null if the recipe has no
  // model, or if that is not known yet.
  of: SetupModel | null;
  evaluated: LiveQueryResult<Evaluated>;
  observations: FitObservation[];
  params: SetupParam[];
  // The options of each galaxy
  galaxies: Options[];
  name: string;
  // Whether the library has not described the recipe yet
  isReading: boolean;
  texts: PictureText[];
}

// What the board shows of a new run: its model at the start values
export function ofDraft(
  { of, evaluated, observations, params, galaxies, name, isReading, texts }: DraftShown,
  look: FitLook,
): Pictured {
  const curves = of && (
    <DraftCurves
      look={look}
      setup={{ project: of.project, setup: of.setup, content: of.content }}
      galaxies={galaxies}
      params={params}
      name={name}
    />
  );
  const lack = galaxies.length > 0 ? <Unmade /> : NOTHING;
  return {
    of,
    evaluated,
    observations,
    params,
    model: 'Model',
    about: 'at the start values',
    name,
    own: curves ? [{ value: 'curves', label: 'Curves', content: curves }] : [],
    texts,
    empty: isReading ? 'Reading the fit…' : lack,
  };
}

const NOTHING = 'No data or model yet';

// Why the library cannot make a model of the recipe, in the words of the list of problems
function Unmade() {
  const error = useProblemList().find(({ problem }) => problem.severity === 'error');
  return error ? (
    <Failure>{[error.place, error.problem.message].filter(Boolean).join(': ')}</Failure>
  ) : (
    NOTHING
  );
}
