// The foot of the sheet of a new run. It says how many parameters the fit frees, and gives the
// reduced χ² at the start values beside that of the last run. If the recipe cannot run, it says
// why. At the end are the choice of the device and Run.
import type { SharedChanges } from '@/entities/fit/changedSince';
import { paramCountsText, type SetupParam } from '@/entities/fit/groups';
import { datasetOf } from '@/entities/fit/recipe/datasets';
import { itemsOf } from '@/entities/fit/recipe/items';
import { useRunsOf } from '@/entities/run/queries';
import { nameInSentence } from '@/entities/run/names';
import { hasResult } from '@/entities/run/states';
import { significant } from '@/shared/lib/format';
import type { Options } from '@/shared/lib/options';
import { Button } from '@/shared/ui/button/Button';
import { useProblemList } from '@/shared/ui/state/ProblemsProvider';
import { FitFoot } from '../FitFoot';
import { DeviceMenu } from './DeviceMenu';

// Whether a recipe can run, according to the library and the machine, and what runs it
export interface Running {
  // Whether the recipe is still being checked
  isPending: boolean;
  // Whether a new run of it is on its way to the server
  isStarting: boolean;
  // `failed` says why the recipe could not be checked, `refusal` why it cannot run. Both are null
  // if there is nothing against it.
  failed: string | null;
  refusal: string | null;
  onRun: () => void;
}

export function DraftFoot({
  project,
  name,
  setup,
  params,
  startChi2,
  shared,
  onDriver,
  isPending,
  isStarting,
  failed,
  refusal,
  onRun,
}: {
  project: string;
  name: string;
  setup: Options;
  params: SetupParam[];
  // The reduced χ² at the start values. Null if it is not known.
  startChi2: number | null;
  shared: SharedChanges | null;
  onDriver: (driver: Options) => void;
} & Running) {
  const problems = useProblemList();
  const errors = problems.filter(({ problem }) => problem.severity === 'error');
  const lacks = lackOf(setup);
  const change =
    shared !== null && shared.changed.length > 0 ? `Changed since ${shared.since}` : null;
  const reason = failed ?? errors[0]?.problem.message ?? lacks ?? change ?? refusal;
  const last = useLastResult(project, name);
  const starts =
    startChi2 === null
      ? ''
      : `Starts at χ²ᵣ ${significant(startChi2, 4)}${last ? `, ${last.name}: ${significant(last.chi2, 4)}` : ''}`;
  return (
    <FitFoot
      lines={
        <>
          {params.length > 0 && <span>{paramCountsText(params)}</span>}
          {errors.length > 0 ? (
            <button
              type="button"
              data-state="failed"
              title={reason ?? undefined}
              onClick={errors[0].lead}
            >
              {errors.length} {errors.length === 1 ? 'error' : 'errors'}
            </button>
          ) : reason !== null ? (
            <span
              data-state={failed !== null ? 'failed' : 'warned'}
              title={reason === change ? `${reason}: ${shared!.changed.join(', ')}` : reason}
            >
              {reason}
            </span>
          ) : (
            <span title={starts || undefined}>{isPending ? 'Checking…' : starts}</span>
          )}
        </>
      }
    >
      <DeviceMenu setup={setup} onChange={onDriver} />
      <Button
        kind="primary"
        disabled={reason !== null || isPending || isStarting}
        title={reason ?? undefined}
        onClick={onRun}
      >
        Run
      </Button>
    </FitFoot>
  );
}

// What the recipe needs before it can run, in words. Null if it has everything.
function lackOf(setup: Options): string | null {
  const observations = itemsOf(setup, 'observations');
  if (itemsOf(setup, 'galaxies').length === 0) return 'No galaxy yet';
  if (observations.length === 0) return 'No observation yet';
  if (observations.every((_, i) => datasetOf(setup, i) === null)) return 'No dataset yet';
  return setup.fitter == null ? 'No fitter yet' : null;
}

// The last run of a fit that has a reduced χ², with that of its best fit. Null if there is none.
function useLastResult(project: string, name: string): { name: string; chi2: number } | null {
  const fitted = (useRunsOf(project, name) ?? []).filter(hasResult);
  const last = fitted.findLast((run) => run.statistics.reduced_chi2 !== null);
  return last ? { name: nameInSentence(last), chi2: last.statistics.reduced_chi2! } : null;
}
