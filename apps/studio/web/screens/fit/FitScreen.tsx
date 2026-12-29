// The screen of a fit: a setup of the project (setups/<name>), with its
// fitter. Over it, its runs, and the button of a new one (see RunsBar);
// the address says the run shown. Of a new run, its sheet is what it fits
// (see DraftSheet): the parameters, and the recipe of its data, its model
// and its fitter; and its pictures, the model at the start values against
// the data. Of a run, its sheet is what it gave (see RunSheet), and its
// pictures, the best fit; the same pictures of either (see FitBoard), so
// that they are compared by going from one to the other. The recipe is
// edited as a draft, described by the library as it settles, and saved as a
// whole (with undo and redo, see SaveControls); Run saves it, and queues a
// run of it on the server.
import { useEffect, useMemo, useState } from 'react';
import { runFileName } from '@/entities/comparison/comparison';
import { inPlace, type SetupParam } from '@/entities/fit/groups';
import { useEvaluation } from '@/entities/evaluation/queries';
import { useSetupDescription } from '@/entities/fit/queries';
import { itemsOf } from '@/entities/fit/recipe/items';
import { withFitterOf, withValuesOf } from '@/entities/fit/recipe/ofRun';
import { placesOf } from '@/entities/fit/recipe/places';
import { needsSolve, withSolves } from '@/entities/fit/recipe/solves';
import { useFitRun } from '@/entities/fit/run';
import { useItemOptions } from '@/entities/fit/useItemOptions';
import { useSharedChanges } from '@/entities/fit/changedSince';
import type { Options } from '@/entities/library/schema';
import { showRun, usePlace, useProjectPath } from '@/entities/project/place';
import { deviceRefusal } from '@/entities/library/devices';
import { useDevices } from '@/entities/library/queries';
import { useRunsOf, useStartRun } from '@/entities/run/queries';
import { isGoing } from '@/entities/run/states';
import { valuesTable } from '@/entities/run/tables';
import { freeValues } from '@/entities/run/values';
import { useBlockHead } from '@/features/blocks/BlockMenu';
import { useMake } from '@/features/blocks/NewBlock';
import { ScreenHead } from '@/features/blocks/ScreenHead';
import { useEditedBlock } from '@/features/drafts/useEditedBlock';
import { useFitterOptions } from '@/features/options/fitterOptions';
import type { AnyRun, SetupModel } from '@/shared/api/contract';
import { hasError, type Problem as FieldProblem } from '@/shared/lib/problems';
import { useLast, useLastAnswer } from '@/shared/lib/useLast';
import { useSettled } from '@/shared/ui/hooks/useSettled';
import { SheetLayout } from '@/shared/ui/sheet/Sheet';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { ScreenFrame, ScreenState } from '@/shared/ui/view/ScreenFrame';
import { FitBoard } from './board/FitBoard';
import { observationShown, useFitLook } from './board/look';
import type { DraftShown } from './board/ofDraft';
import type { RunShown } from './board/ofRun';
import { DraftSheet } from './draft/DraftSheet';
import { DeleteRunDialog } from './run/DeleteRunDialog';
import { RunsBar } from './run/RunsBar';
import { RunSheet, tabled, useRunResult } from './run/RunSheet';
import { LogText, RecipeText } from './run/Texts';
import { SetupMap } from './SetupMap';

const NO_PARAMS: SetupParam[] = [];
const NO_RUNS: AnyRun[] = [];

export function FitScreen({ name }: { name: string }) {
  const project = useProjectPath();
  const { screen } = usePlace();
  const draft = useEditedBlock(project, 'setups', name);
  const number = (screen.kind === 'block' ? screen.run : undefined) ?? null;
  const known = useRunsOf(project, name);
  const entries = known ?? NO_RUNS;
  const current = entries.find((entry) => entry.number === number) ?? null;
  const show = (entry: AnyRun | null) => showRun(entry?.number ?? null);
  const [deleting, setDeleting] = useState<AnyRun | null>(null);
  const run = useFitRun(current);
  const deletable = current !== null && !isGoing(current) ? current : null;
  const head = useBlockHead(project, 'setups', name, {
    draft,
    more: deletable
      ? [{ label: `Delete run ${deletable.number}…`, onClick: () => setDeleting(deletable) }]
      : [],
  });

  // (described by the library as it settles)
  const settled = useSettled(draft.options, 300);
  const description = useSetupDescription(
    settled ? { project, setup: name, content: settled } : null,
  );
  // (of a recipe that the library cannot set up, as they were before)
  const parameters = description.data?.parameters;
  const isDescribed =
    description.isSuccess && !description.isPlaceholderData && settled === draft.options;
  // (its flux scales that nothing gives a value are solved from the data,
  // as the recipe then says; its checks wait for it to)
  const { options, fill } = draft;
  const isUnsolved =
    parameters !== undefined &&
    options !== undefined &&
    (isDescribed ? withSolves(options, parameters) !== options : parameters.some(needsSolve));
  const isToSolve = isDescribed && isUnsolved;
  useEffect(() => {
    if (isToSolve) fill((s) => withSolves(s, parameters));
  }, [isToSolve, parameters, fill]);
  const isPending = description.isPending || isUnsolved;
  const problems = useMemo(
    () => (isPending ? [] : (description.data?.problems ?? [])),
    [description.data, isPending],
  );
  const params =
    useLast(parameters?.length === 0 && hasError(problems) ? undefined : parameters) ?? NO_PARAMS;
  // (each at the field that fixes it, see ProblemsProvider; a fit
  // without galaxies has no parameters: that it needs them says nothing
  // more)
  const isBare = settled !== undefined && itemsOf(settled, 'galaxies').length === 0;
  // Also a recipe with an error is evaluated: the model may not need what is
  // wrong, e.g. a limit for the fitter; else it keeps its last picture
  const look = useFitLook();
  const observed = itemsOf(options ?? {}, 'observations');
  const seen = observationShown(look, observed.length);
  const of: SetupModel | null =
    options !== undefined && params.length > 0
      ? {
          kind: 'setup',
          project,
          setup: name,
          content: options,
          observation_index: seen,
          part: null,
        }
      : null;
  const evaluated = useEvaluation(run === null && !isToSolve ? of : null);
  const { data: last, error, isStale } = useLastAnswer(evaluated);
  // What is wrong as it evaluates the observation shown, warnings
  const notes = error ? undefined : last?.problems;
  const startChi2 = of === null || isStale ? null : (last?.statistics?.reduced_chi2 ?? null);
  const shownProblems = useMemo<FieldProblem[]>(
    () => [
      ...problems.filter((p) => !(isBare && p.path.length === 1 && p.path[0] === 'params')),
      ...(notes ?? []).map((note) => ({ ...note, path: ['observations', seen] })),
    ],
    [problems, isBare, notes, seen],
  );
  const places = useMemo(() => placesOf(settled ?? {}), [settled]);
  // (the machine: null if it has the device that the recipe names)
  const noDevice = deviceRefusal(draft.options ?? {}, useDevices().data);
  const submit = useStartRun(project);
  // (fails as the errors of the draft and of the run say)
  const start = async () => {
    await draft.save();
    show(await submit.mutateAsync(name));
  };
  // (with the parameters and the fitter that a recipe of a run has)
  const startFrom = (recipe: Options) => {
    draft.edit((s) =>
      withFitterOf(
        withValuesOf(
          s,
          params.map((p) => p.name),
          recipe,
        ),
        recipe,
        sharedFitter,
      ),
    );
    show(null);
  };
  const sharedFitter = useFitterOptions(project, draft.options?.fitter);
  const shared = useSharedChanges(project, name, entries);
  const make = useMake();

  const result = useRunResult(run);
  const galaxies = useItemOptions(project, options ?? {}, 'galaxies');
  const observations = useItemOptions(project, options ?? {}, 'observations');
  const setup = draft.options;
  const drafted: DraftShown = {
    of,
    evaluated,
    observations: observed.map((item, i) => {
      const type = observations[i]?.type;
      return { name: item.name ?? item.piece, type: typeof type === 'string' ? type : null };
    }),
    // Each under its name in the fit, as the recipe of a run has it
    galaxies: itemsOf(options ?? {}, 'galaxies').map(({ name }, i) => ({
      ...galaxies[i],
      ...(name !== null && { name }),
    })),
    params,
    name,
    isReading: description.isPending,
    texts:
      settled && !isBare
        ? [
            {
              key: 'map',
              title: 'What it fits',
              content: <SetupMap project={project} setup={settled} defs={draft.defs} />,
            },
          ]
        : [],
  };
  const ran: RunShown | null = run && {
    run,
    galaxies: run.recipe ? inPlace(run.recipe, 'galaxies') : [],
    free: freeValues(result.values, result.groups),
    name: runFileName(name, run.entry.number),
    texts: [
      { key: 'recipe', title: 'Recipe', content: <RecipeText run={run} /> },
      { key: 'log', title: 'Log', content: <LogText run={run} /> },
    ],
    table: () => valuesTable(tabled(result)),
  };
  return (
    <ProblemsProvider problems={shownProblems} places={places}>
      <ScreenFrame>
        <ScreenHead
          title={head.title}
          saving={draft}
          error={submit.error?.message}
          menu={head.menu}
        />
        <ScreenState error={draft.error?.message} reading={!(setup && known) && 'the fit'} />
        {setup && known && (
          <>
            <RunsBar project={project} entries={entries} current={current} onShow={show} />
            <SheetLayout
              sheet={
                run ? (
                  <RunSheet run={run} result={result} onUse={startFrom} />
                ) : (
                  <DraftSheet
                    project={project}
                    name={name}
                    setup={setup}
                    draft={draft}
                    params={params}
                    description={description.data}
                    startChi2={startChi2}
                    isDescribed={isDescribed && !description.isFetching}
                    shared={shared}
                    running={{
                      isPending,
                      isStarting: submit.isPending || draft.saving,
                      failed: description.error?.message ?? null,
                      refusal: description.data?.fit_problem ?? noDevice,
                      onRun: () => void start().catch(() => undefined),
                    }}
                    onNewFit={() => make('setups', draft.options, name, true)}
                  />
                )
              }
              picture={<FitBoard look={look} draft={drafted} shown={ran} />}
            />
          </>
        )}
        {deleting && (
          <DeleteRunDialog
            project={project}
            entry={deleting}
            onClose={() => setDeleting(null)}
            onDeleted={() => {
              setDeleting(null);
              // (the address does not say a run that is gone)
              if (deleting.number === number) showRun(null, true);
            }}
          />
        )}
      </ScreenFrame>
    </ProblemsProvider>
  );
}
