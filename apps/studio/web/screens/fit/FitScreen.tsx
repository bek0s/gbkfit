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
import { useDebouncedValue } from '@mantine/hooks';
import { useEffect, useMemo, useState } from 'react';
import { useDevices, useSetupDescription, useSetupObserved, useSubmitJob } from '../../api/queries';
import { runFileName } from '../../components/comparison';
import {
  hasError,
  ProblemsProvider,
  problemText,
  type Problem as FieldProblem,
} from '../../components/Problems';
import { SheetLayout } from '../../components/ui/sheet';
import { useLast } from '../../components/useLast';
import { useBlockHead } from '../../shell/BlockMenu';
import { useMake } from '../../shell/Making';
import { ScreenHead } from '../../shell/ScreenHead';
import { useStudio } from '../../studio';
import { useEditedBlock } from '../editing';
import { deviceRefusal } from './DeviceMenu';
import { DraftSheet } from './DraftSheet';
import { useFitterOptions } from './fitter';
import { FitBoard, useFitLook, type DraftShown, type RunShown } from './FitBoard';
import { useItemOptions, type SetupParam } from './RecipeTab';
import {
  itemsOf,
  needsSolve,
  placesOf,
  withFitterOf,
  withSolves,
  withValuesOf,
  type Options,
} from './recipe';
import { valuesTable } from './resultTables';
import { observationType, useFitRun } from './run';
import { DeleteRunDialog, useFitRuns, useSharedChanges, type RunEntry } from './Runs';
import { RunsBar } from './RunsBar';
import { freeValues } from './resultValues';
import { galaxiesOf, RunSheet, tabled, useRunResult } from './RunSheet';
import { SetupMap } from './SetupMap';
import { LogText, RecipeText } from './Texts';

const NO_PARAMS: SetupParam[] = [];

export function FitScreen({ name }: { name: string }) {
  const { project, screen, showRun } = useStudio();
  const root = project ?? '.';
  const draft = useEditedBlock(root, 'setups', name);
  const { path } = draft;
  const number = (screen.kind === 'block' ? screen.run : undefined) ?? null;
  const entries = useFitRuns(root, name, path);
  // (the run waited for, by the id of its job, once it is queued: it has no
  // number yet, which the address shows it by)
  const [awaited, setAwaited] = useState<string | null>(null);
  const current =
    entries.find((entry) =>
      number !== null ? entry.number === number : awaited !== null && entry.job?.id === awaited,
    ) ?? null;
  const show = (entry: RunEntry | null) => {
    setAwaited(entry?.number === null ? (entry.job?.id ?? null) : null);
    showRun(entry?.number ?? null);
  };
  // (the run waited for has its number: the address takes it)
  const arrived = number === null ? (current?.number ?? null) : null;
  useEffect(() => {
    if (arrived === null) return;
    setAwaited(null);
    showRun(arrived, true);
  }, [arrived, showRun]);
  const [deleting, setDeleting] = useState<(RunEntry & { run: string }) | null>(null);
  const run = useFitRun(current);
  const deletable = current?.run && !run?.isRunning ? { ...current, run: current.run } : null;
  const head = useBlockHead(
    root,
    'setups',
    name,
    draft,
    deletable
      ? [{ label: `Delete run ${deletable.number}…`, onClick: () => setDeleting(deletable) }]
      : [],
  );

  // (described by the library as it settles)
  const [settled] = useDebouncedValue(draft.options, 300);
  const description = useSetupDescription(path, settled);
  // (of a recipe that the library cannot set up, as they were before)
  const parameters = description.data?.parameters;
  const isDescribed =
    description.isSuccess && !description.isPlaceholderData && settled === draft.options;
  // (its flux scales that nothing gives a value are solved from the data,
  // as the recipe then says; its checks wait for it to)
  const { options, complete } = draft;
  const isUnsolved =
    parameters !== undefined &&
    options !== undefined &&
    (isDescribed ? withSolves(options, parameters) !== options : parameters.some(needsSolve));
  useEffect(() => {
    if (isDescribed && isUnsolved) complete((s) => withSolves(s, parameters));
  }, [isDescribed, isUnsolved, parameters, complete]);
  const isPending = description.isPending || isUnsolved;
  const problems = useMemo(
    () => (isPending ? [] : (description.data?.problems ?? [])),
    [description.data, isPending],
  );
  const params =
    useLast(parameters?.length === 0 && hasError(problems) ? undefined : parameters) ?? NO_PARAMS;
  // (each at the field that fixes it, see components/Problems; a fit
  // without galaxies has no parameters: that it needs them says nothing
  // more)
  const isBare = settled !== undefined && itemsOf(settled, 'galaxies').length === 0;
  const isDrawn = settled !== undefined && params.length > 0;
  // (and what it notes as it evaluates the observation shown, warnings)
  const look = useFitLook();
  const seen = Math.min(
    look.observation,
    Math.max(0, itemsOf(settled ?? {}, 'observations').length - 1),
  );
  const notes = useSetupObserved(path, isDrawn && run === null ? settled : undefined, seen).data
    ?.notes;
  const shownProblems = useMemo<FieldProblem[]>(
    () => [
      ...problems
        .filter((p) => !(isBare && p.path.length === 1 && p.path[0] === 'params'))
        .map((p) => ({ ...p, message: problemText(p.message) })),
      ...(notes ?? []).map((note) => ({
        severity: 'warning' as const,
        path: ['observations', seen],
        message: problemText(note),
      })),
    ],
    [problems, isBare, notes, seen],
  );
  const places = useMemo(() => placesOf(settled ?? {}), [settled]);
  // (the machine: null if it has the device that the recipe names)
  const noDevice = deviceRefusal(draft.options ?? {}, useDevices().data);
  const submit = useSubmitJob();
  // (fails as the errors of the draft and of the job say)
  const start = async () => {
    await draft.save();
    const job = await submit.mutateAsync({
      task: 'fit',
      options: { config: path },
      preview: false,
    });
    setAwaited(job.id);
    showRun(null);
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
  const sharedFitter = useFitterOptions(root, draft.options?.fitter);
  const shared = useSharedChanges(root, path, entries);
  const make = useMake();

  const result = useRunResult(run, params);
  const galaxies = useItemOptions(root, settled ?? {}, 'galaxies');
  const observations = useItemOptions(root, settled ?? {}, 'observations');
  if (project === null) return null;
  const setup = draft.options;
  const drafted: DraftShown = {
    path,
    setup: settled,
    observations: itemsOf(settled ?? {}, 'observations').map((item, i) => ({
      name: item.name ?? item.piece,
      type: observationType(observations[i]),
    })),
    galaxies: galaxies.map((galaxy) => galaxy ?? {}),
    name,
    // (also of a recipe with an error: the model may not need what is
    // wrong, e.g. a limit for the fitter; else it keeps its last picture)
    isDrawn,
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
    galaxies: galaxiesOf(run.best),
    free: freeValues(result.values, result.groups),
    name: run.entry.number === null ? name : runFileName(name, run.entry.number),
    texts: [
      { key: 'recipe', title: 'Recipe', content: <RecipeText run={run} /> },
      { key: 'log', title: 'Log', content: <LogText run={run} /> },
    ],
    table: () => valuesTable(tabled(result)),
  };
  return (
    <ProblemsProvider problems={shownProblems} places={places}>
      <section className="screen fit">
        <ScreenHead
          title={head.title}
          saving={draft}
          error={submit.error?.message}
          menu={head.menu}
        />
        {draft.error && <p className="error screen-error">{draft.error.message}</p>}
        {!setup ? (
          !draft.error && <p className="note screen-error">Reading the fit…</p>
        ) : (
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
                    isDescribed={isDescribed && !description.isFetching}
                    shared={shared}
                    running={{
                      isPending,
                      isStarting: submit.isPending || draft.saving,
                      failed: description.error?.message ?? null,
                      refusal: description.data?.fit_refusal ?? noDevice,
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
      </section>
    </ProblemsProvider>
  );
}
