// The sheet of a run of a fit. It has the values (see RunValues), which are those of the best model
// so far while the fit runs, and the statistics (see RunStatistics).
//
// The foot says how the run ended or what it is doing. Its buttons stop a run, resume one that was
// stopped, or take its settings to a new run, with its best values if it has any. Nothing in a run
// can be changed.
import { upperFirst } from '@mantine/hooks';
import { useMemo, useState } from 'react';
import { useEvaluation } from '@/entities/evaluation/queries';
import { modelsInPlace, valueGroups, type Group } from '@/entities/fit/groups';
import type { FitRun } from '@/entities/run/fitRun';
import { useDefs } from '@/entities/library/queries';
import { progressText } from '@/entities/run/progress';
import { useCurvesOfGalaxies } from '@/entities/run/queries';
import {
  massValuesOf,
  valuesSoFar,
  type MassValues,
  type TabledValue,
} from '@/entities/run/values';
import { useResume, useStop } from '@/features/fits/runActions';
import type { ResultValue } from '@/shared/api/contract';
import { duration, grouped } from '@/shared/lib/format';
import type { Options } from '@/shared/lib/options';
import { useRemembered } from '@/shared/lib/remember';
import { Button } from '@/shared/ui/button/Button';
import { Sheet } from '@/shared/ui/sheet/Sheet';
import { Tabs } from '@/shared/ui/view/Tabs';
import { FitFoot } from '../FitFoot';
import { RunStatistics } from './RunStatistics';
import { RunValues } from './RunValues';

// The parameters of a run: their values, the same values grouped by the part of the model that they
// belong to, and the scales of the mass of its galaxies
export interface RunResult {
  values: ResultValue[];
  groups: Group<ResultValue>[];
  masses: MassValues[];
}

// The parameters of a run at its best fit, or, if it has no result, at its best model so far
export function useRunResult(run: FitRun | null): RunResult {
  const defs = useDefs();
  const recipe = run?.recipe ?? null;
  const galaxies = recipe ? modelsInPlace(recipe, 'galaxies') : [];
  const curves = useCurvesOfGalaxies(
    run?.entry ?? null,
    run?.result && run.bestFit ? galaxies.length : 0,
  );
  const masses = curves.flatMap(({ data }, i) => {
    const scales = data?.mass_scales ?? [];
    const prefix = galaxies.length > 1 ? `${galaxies[i].name ?? `galaxy ${i + 1}`}.` : '';
    return [...new Set(scales.map((scale) => scale.component))].map((component) => ({
      component,
      prefix,
      scales: scales.filter((scale) => scale.component === component),
    }));
  });
  const values = run?.result?.values ?? valuesSoFar(run?.elements ?? [], run?.progress.best ?? {});
  const groups = useMemo(() => valueGroups(values, recipe, defs), [values, recipe, defs]);
  return { values, groups, masses };
}

// The values of a run as the rows of a table: those of its parameters and the scales of its mass
export function tabled({ values, masses }: RunResult): TabledValue[] {
  return [...values, ...masses.flatMap(massValuesOf)];
}

// Takes the settings of a recipe to a new run
type OnUse = (recipe: Options) => void;

export function RunSheet({ run, result, onUse }: { run: FitRun; result: RunResult; onUse: OnUse }) {
  const [tab, setTab] = useRemembered<'values' | 'statistics'>('fit-run-tab', 'values');
  const [query, setQuery] = useState('');
  const evaluated = useEvaluation(
    run.result && run.bestFit
      ? { kind: 'run', run_id: run.entry.id, observation_index: 0, part: null }
      : null,
  );
  // While a run is evaluated, the answer can still be that of the run before. It is not used.
  const seen = evaluated.isPlaceholderData ? undefined : evaluated.data;
  return (
    <Sheet
      label="The run"
      head={
        <Tabs
          label="What of the run"
          items={[
            { value: 'values', label: 'Parameters' },
            { value: 'statistics', label: 'Statistics' },
          ]}
          value={tab}
          onChange={setTab}
        />
      }
      foot={<RunFoot run={run} onUse={onUse} />}
    >
      {tab === 'values' ? (
        <RunValues
          run={run}
          result={result}
          placement={seen?.placement ?? null}
          query={query}
          onQuery={setQuery}
        />
      ) : (
        <RunStatistics run={run} evaluated={seen?.statistics ?? null} />
      )}
    </Sheet>
  );
}

function RunFoot({ run, onUse }: { run: FitRun; onUse: OnUse }) {
  const stop = useStop(run.entry);
  const resume = useResume(run.entry);
  const { state } = run;
  const progress = run.isRunning ? progressText(run.progress.points) : null;
  const { recipe, bestFit, result } = run;
  const first =
    run.entry.state === 'queued'
      ? 'Waiting for a free place'
      : progress
        ? upperFirst(progress.doing)
        : state.state === 'complete'
          ? 'Converged'
          : state.word;
  const failed = (stop?.error ?? resume?.error)?.message;
  const second = progress
    ? [progress.models, progress.left].filter(Boolean).join(', ')
    : result
      ? `${grouped(result.nevals)} evaluations, ${duration(result.elapsed)}`
      : null;
  return (
    <FitFoot
      lines={
        <>
          <span data-state={state.state} title={state.warning ?? run.stopped ?? undefined}>
            {first}
          </span>
          {failed ? (
            <span data-state="failed" title={failed}>
              {failed}
            </span>
          ) : (
            second && <span title={second}>{second}</span>
          )}
        </>
      }
    >
      {stop && (
        <Button
          disabled={stop.isAsked}
          title="A fit keeps its best values so far"
          onClick={() => stop.onStop()}
        >
          Stop
        </Button>
      )}
      {resume && (
        <Button disabled={resume.isPending} title="From where it stopped" onClick={resume.onResume}>
          Resume
        </Button>
      )}
      {!run.isRunning && recipe && (
        <Button onClick={() => onUse(bestFit ?? recipe)}>New run from this</Button>
      )}
    </FitFoot>
  );
}
