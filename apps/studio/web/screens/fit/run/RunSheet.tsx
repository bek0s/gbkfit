// The sheet of a run of a fit: its values (see RunValues; while it runs,
// those of the best model so far), and its statistics (see RunStatistics);
// and at its foot, how it ended, or what it is doing, with what stops it
// while it runs, resumes one that stopped, or takes its settings to a new
// run (at its best values, if it has any). Nothing of a run can be changed.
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

// What a run gave of its parameters: their values, also by what makes them,
// and the scales of the mass of its galaxies
export interface RunResult {
  values: ResultValue[];
  groups: Group<ResultValue>[];
  masses: MassValues[];
}

// What a run gave: of its best fit or, without a result, of its best model
// so far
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

// The values of a run, as the rows of a table: those of the parameters,
// and the scales of its mass
export function tabled({ values, masses }: RunResult): TabledValue[] {
  return [...values, ...masses.flatMap(massValuesOf)];
}

// (onUse: takes what a recipe of the run has to a new run)
type OnUse = (recipe: Options) => void;

export function RunSheet({ run, result, onUse }: { run: FitRun; result: RunResult; onUse: OnUse }) {
  const [tab, setTab] = useRemembered<'values' | 'statistics'>('fit-run-tab', 'values');
  const [query, setQuery] = useState('');
  const evaluated = useEvaluation(
    run.result && run.bestFit
      ? { kind: 'run', run_id: run.entry.id, observation_index: 0, part: null }
      : null,
  );
  // Not of the run shown before, while this one is evaluated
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
