import type { Evaluated } from '@/entities/evaluation/queries';
import type { SetupParam } from '@/entities/fit/groups';
import type { Options } from '@/entities/library/schema';
import type { SetupModel } from '@/shared/api/contract';
import type { LiveQueryResult } from '@/shared/api/live';
import { Failure } from '@/shared/ui/state/Note';
import { useProblemList } from '@/shared/ui/state/ProblemsProvider';
import type { PictureText } from '@/shared/ui/view/ViewTabs';
import { DraftCurves } from './FitCurves';
import type { FitLook } from './look';
import type { FitObservation, Pictured } from './ObservedBoard';

// A fit as a new run of it starts
export interface DraftShown {
  // What is evaluated of it, through the observation shown; null: it has no model, or that is
  // not known yet
  of: SetupModel | null;
  evaluated: LiveQueryResult<Evaluated>;
  observations: FitObservation[];
  params: SetupParam[];
  // Their options
  galaxies: Options[];
  name: string;
  // Whether it is not known yet
  isReading: boolean;
  texts: PictureText[];
}

// The model at the start values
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

// Why the library cannot make a model of a recipe, as the list of its problems says it
function Unmade() {
  const error = useProblemList().find(({ problem }) => problem.severity === 'error');
  return error ? (
    <Failure>{[error.place, error.problem.message].filter(Boolean).join(': ')}</Failure>
  ) : (
    NOTHING
  );
}
