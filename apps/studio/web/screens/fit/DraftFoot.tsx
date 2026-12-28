// The foot of the sheet of a new run: how many of its parameters the fit
// frees, and the reduced χ² where it starts, beside that of the last run
// (how long it takes in the tooltip); or, of one that cannot run, why; then
// where it runs, and Run.
import { lowerFirst } from '@mantine/hooks';
import { useSetupCost, useSetupStartChi2 } from '../../api/queries';
import { significant } from '../../components/format';
import { useProblemList } from '../../components/Problems';
import { Button } from '../../components/ui/basics';
import { DeviceMenu } from './DeviceMenu';
import { countsText } from './groups';
import type { SetupParam } from './Recipe';
import { datasetOf, itemsOf, type Options } from './recipe';
import { nameOf, useFitRuns, useResultGlances, type SharedChanges } from './Runs';
import { costText } from './time';

// Whether a recipe can run, as the library and the machine say, and what
// runs it
export interface Running {
  // (whether it is still being checked)
  isPending: boolean;
  // (whether a run of it is on its way to the server)
  isStarting: boolean;
  // Why it could not be checked, and why it cannot run (null: it can)
  failed: string | null;
  refusal: string | null;
  onRun: () => void;
}

export function DraftFoot({
  project,
  name,
  path,
  setup,
  params,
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
  path: string;
  setup: Options;
  params: SetupParam[];
  shared: SharedChanges | null;
  onDriver: (driver: Options) => void;
} & Running) {
  const problems = useProblemList();
  const errors = problems.filter(({ problem }) => problem.severity === 'error');
  const lacks = lackOf(setup);
  const change = shared !== null && shared.changed.length > 0 ? `Changed since ${shared.since}` : null;
  const reason = failed ?? errors[0]?.problem.message ?? lacks ?? change ?? refusal;
  // (a model is timed once the pictures have their first one)
  const chi2 = useSetupStartChi2(path, setup);
  const cost = useSetupCost(path, setup, countsText(params), chi2 !== null && reason === null);
  const last = useLastResult(project, name, path);
  const time = cost.data ? costText(cost.data, typeof setup.workers === 'number' ? setup.workers : 1) : cost.error ? `Its time is not known: ${cost.error.message}` : undefined;
  const starts = chi2 === null ? '' : `Starts at χ²ᵣ ${significant(chi2, 4)}${last ? `, ${last.name}: ${significant(last.chi2, 4)}` : ''}`;
  return (
    <>
      <div className="fit-state">
        {params.length > 0 && <span>{countsText(params)}</span>}
        {errors.length > 0 ? (
          <button type="button" data-state="failed" title={reason ?? undefined} onClick={errors[0].lead}>
            {errors.length} {errors.length === 1 ? 'error' : 'errors'}
          </button>
        ) : reason !== null ? (
          <span data-state={failed !== null ? 'failed' : 'warned'} title={reason === change ? `${reason}: ${shared!.changed.join(', ')}` : reason}>
            {reason}
          </span>
        ) : (
          <span title={[starts, time].filter(Boolean).join('\n')}>{isPending ? 'Checking…' : starts}</span>
        )}
      </div>
      <span className="fit-foot-end">
        <DeviceMenu setup={setup} onChange={onDriver} />
        <Button kind="primary" disabled={reason !== null || isPending || isStarting} title={reason ?? undefined} onClick={onRun}>
          Run
        </Button>
      </span>
    </>
  );
}

// What a recipe still lacks to run, in words (null: nothing)
function lackOf(setup: Options): string | null {
  const observations = itemsOf(setup, 'observations');
  if (itemsOf(setup, 'galaxies').length === 0) return 'No galaxy yet';
  if (observations.length === 0) return 'No observation yet';
  if (observations.every((_, i) => datasetOf(setup, i) === null)) return 'No dataset yet';
  return setup.fitter == null ? 'No fitter yet' : null;
}

// The last run of a fit that has a result, and the reduced χ² of its best
// fit (null: no run has one)
function useLastResult(project: string, name: string, path: string): { name: string; chi2: number } | null {
  const entries = useFitRuns(project, name, path);
  const results = useResultGlances(entries.map((entry) => entry.run ?? ''));
  const i = results.findLastIndex((result) => result?.chi2 != null);
  return i < 0 ? null : { name: lowerFirst(nameOf(entries[i])), chi2: results[i]!.chi2! };
}
