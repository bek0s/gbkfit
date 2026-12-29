// The sheet of a run of a fit: its values (see RunValues; while it runs,
// those of the best model so far), and its statistics (see RunStatistics);
// and at its foot, how it ended, or what it is doing, with what stops it
// while it runs, resumes one that stopped, or takes its settings to a new
// run (at its best values, if it has any). Nothing of a run can be changed.
import { upperFirst } from '@mantine/hooks';
import { useState } from 'react';
import { groupsOf, type Group, type SetupParam } from '@/entities/fit/groups';
import { progressText } from '@/entities/fit/progress';
import { itemsOf, type Options } from '@/entities/fit/recipe';
import {
  massValuesOf,
  useParamFacts,
  valuesOf,
  valuesSoFar,
  type ResultValue,
} from '@/entities/fit/resultValues';
import type { FitRun } from '@/entities/fit/run';
import type { Defs } from '@/entities/library/schema';
import {
  useCurvesOfGalaxies,
  useSchema,
  useSetupDescriptions,
  useSetupObserved,
} from '@/shared/api/queries';
import { duration, grouped } from '@/shared/lib/format';
import { useRemembered } from '@/shared/lib/remember';
import { Button } from '@/shared/ui/button/buttons';
import { Sheet } from '@/shared/ui/sheet/sheet';
import { Tabs } from '@/shared/ui/view/views';
import { useResume, useStop } from './RunActions';
import { RunStatistics } from './RunStatistics';
import { RunValues, type MassValues } from './RunValues';

// What a run gave of its parameters: their groups, their values, and the
// scales of the mass of its galaxies
export interface RunResult {
  groups: Group[];
  values: ResultValue[];
  masses: MassValues[];
}

// (of its best fit; while it runs, of the best model so far, as the recipe
// that it runs has the parameters; those of the fit, which its runs share,
// until the library has described it)
export function useRunResult(run: FitRun | null, ofFit: SetupParam[]): RunResult {
  const defs = (useSchema().data as { $defs?: Defs } | undefined)?.$defs;
  const recipe = run?.isRunning ? run.config : (run?.best ?? null);
  const path = (run?.isRunning ? run.pathOf('config') : run?.bestPath) ?? null;
  const [facts] = useParamFacts([path]);
  const [description] = useSetupDescriptions([{ path: path ?? '', setup: recipe ?? undefined }]);
  const params = description?.parameters ?? ofFit;
  const galaxies = galaxiesOf(recipe);
  const result = run?.isRunning ? null : (run?.result ?? null);
  const curves = useCurvesOfGalaxies(run?.run ?? '', result && run?.bestPath ? galaxies.length : 0);
  const masses = curves.flatMap(({ data }, i) => {
    const scales = data?.masses ?? [];
    const galaxy = galaxies.length > 1 ? `${galaxies[i].name ?? `galaxy ${i + 1}`}.` : '';
    return [...new Set(scales.map((scale) => scale.component))].map((component) => ({
      label: `${galaxy}${component}`,
      scales: scales.filter((scale) => scale.component === component),
    }));
  });
  const so = run?.reports.at(-1)?.best;
  return {
    groups: recipe
      ? groupsOf(
          params,
          recipe,
          { galaxies, lenses: itemsOf(recipe, 'lenses').map(({ options }) => options) },
          defs,
        )
      : [],
    values: result ? valuesOf(result, facts) : so ? valuesSoFar(so, params, facts) : [],
    masses,
  };
}

// The options of the galaxies of a recipe, in their order
export function galaxiesOf(recipe: Options | null): Options[] {
  return recipe ? itemsOf(recipe, 'galaxies').map((galaxy) => galaxy.options ?? {}) : [];
}

// The values of a run, as the rows of a table: those of the parameters,
// and the scales of its mass
export function tabled({ values, masses }: RunResult): ResultValue[] {
  return [...values, ...masses.flatMap(massValuesOf)];
}

// (onUse: takes what a recipe of the run has to a new run)
type OnUse = (recipe: Options) => void;

export function RunSheet({ run, result, onUse }: { run: FitRun; result: RunResult; onUse: OnUse }) {
  const [tab, setTab] = useRemembered<'values' | 'statistics'>('fit-run-tab', 'values');
  const [query, setQuery] = useState('');
  const { data } = useSetupObserved(
    run.bestPath ?? '',
    run.result && run.bestPath && !run.isRunning ? null : undefined,
    0,
  );
  // (not of the run shown before, while this one is evaluated)
  const seen = data?.path === run.bestPath ? data : undefined;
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
        <RunStatistics run={run} merits={seen?.merits ?? null} />
      )}
    </Sheet>
  );
}

function RunFoot({ run, onUse }: { run: FitRun; onUse: OnUse }) {
  const stop = useStop(run.entry);
  const resume = useResume(run.run, run.state.state, run.products);
  const { state } = run;
  const progress = run.isRunning ? progressText(run.reports) : null;
  const { config, best, result } = run;
  const first =
    state.state === 'queued'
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
      ? `${grouped(result.nevals)} evaluations, ${duration(result.time)}`
      : null;
  return (
    <>
      <div className="fit-state">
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
      </div>
      <span className="fit-foot-end">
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
          <Button title="From where it stopped" onClick={resume.onResume}>
            Resume
          </Button>
        )}
        {!run.isRunning && config && (
          <Button onClick={() => onUse(best ?? config)}>New run from this</Button>
        )}
      </span>
    </>
  );
}
