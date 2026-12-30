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
import { useMemo, useState } from 'react';
import { useSharedChanges } from '@/entities/fit/changedSince';
import { modelsInPlace } from '@/entities/fit/groups';
import { withFitterOf, withValuesOf } from '@/entities/fit/recipe/ofRun';
import { deviceRefusal } from '@/entities/library/devices';
import { useDevices } from '@/entities/library/queries';
import { showRun, usePageLocation, useProjectPath } from '@/entities/location/pageLocation';
import { useFitRun } from '@/entities/run/fitRun';
import { runFileName } from '@/entities/run/names';
import { useRunsOf, useStartRun } from '@/entities/run/queries';
import { isGoing } from '@/entities/run/states';
import { valuesTable } from '@/entities/run/tables';
import { freeValues } from '@/entities/run/values';
import { useFitterOptions } from '@/features/options/fitterOptions';
import { useMake } from '@/features/pieces/NewPiece';
import { usePieceHead } from '@/features/pieces/PieceMenu';
import { ScreenHead } from '@/features/pieces/ScreenHead';
import type { AnyRun } from '@/shared/api/contract';
import type { Options } from '@/shared/lib/options';
import { SheetLayout } from '@/shared/ui/sheet/Sheet';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { ScreenFrame, ScreenState } from '@/shared/ui/view/ScreenFrame';
import { FitBoard } from './board/FitBoard';
import { useFitLook } from './board/look';
import type { RunShown } from './board/ofRun';
import { DraftSheet } from './draft/DraftSheet';
import { DeleteRunDialog } from './run/DeleteRunDialog';
import { RunsBar } from './run/RunsBar';
import { RunSheet, tabled, useRunResult } from './run/RunSheet';
import { LogText, RecipeText } from './run/Texts';
import { SetupMap } from './SetupMap';
import { useSetupDraft } from './useSetupDraft';

const NO_RUNS: AnyRun[] = [];

export function FitScreen({ name }: { name: string }) {
  const project = useProjectPath();
  const { screen } = usePageLocation();
  const number = (screen.kind === 'piece' ? screen.run : undefined) ?? null;
  const known = useRunsOf(project, name);
  const entries = known ?? NO_RUNS;
  const current = entries.find((entry) => entry.number === number) ?? null;
  const show = (entry: AnyRun | null) => showRun(entry?.number ?? null);
  const [deleting, setDeleting] = useState<AnyRun | null>(null);
  const run = useFitRun(current);
  const look = useFitLook();
  const setup = useSetupDraft(project, name, { look, isShown: run === null });
  const { draft, params } = setup;
  const { options } = draft;
  const deletable = current !== null && !isGoing(current) ? current : null;
  const head = usePieceHead(project, 'setups', name, {
    draft,
    more: deletable
      ? [{ label: `Delete run ${deletable.number}…`, onClick: () => setDeleting(deletable) }]
      : [],
  });

  // (the machine: null if it has the device that the recipe names)
  const noDevice = deviceRefusal(options ?? {}, useDevices().data);
  const submit = useStartRun(project);
  // (fails as the errors of the draft and of the run say)
  const start = async () => {
    await draft.save();
    show(await submit.mutateAsync(name));
  };
  // (with the parameters and the fitter that a recipe of a run has)
  const sharedFitter = useFitterOptions(project, options?.fitter);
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
  const shared = useSharedChanges(project, name, entries);
  const make = useMake();

  const result = useRunResult(run);
  const { values, groups } = result;
  const free = useMemo(() => freeValues(values, groups), [values, groups]);
  const texts = setup.settled
    ? [
        {
          key: 'map',
          title: 'What it fits',
          content: <SetupMap project={project} setup={setup.settled} defs={draft.defs} />,
        },
      ]
    : [];
  const ran: RunShown | null = run && {
    run,
    galaxies: run.recipe ? modelsInPlace(run.recipe, 'galaxies') : [],
    free,
    name: runFileName(run.entry),
    texts: [
      { key: 'recipe', title: 'Recipe', content: <RecipeText run={run} /> },
      { key: 'log', title: 'Log', content: <LogText run={run} /> },
    ],
    table: () => valuesTable(tabled(result)),
  };
  return (
    <ProblemsProvider problems={setup.problems} places={setup.places}>
      <ScreenFrame>
        <ScreenHead
          title={head.title}
          saving={draft}
          error={submit.error?.message}
          menu={head.menu}
        />
        <ScreenState error={draft.error?.message} reading={!(options && known) && 'the fit'} />
        {options && known && (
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
                    setup={options}
                    draft={draft}
                    params={params}
                    description={setup.description}
                    startChi2={setup.startChi2}
                    isDescribed={setup.isDescribed}
                    shared={shared}
                    running={{
                      isPending: setup.isPending,
                      isStarting: submit.isPending || draft.saving,
                      failed: setup.failed,
                      refusal: setup.description?.fit_problem ?? noDevice,
                      onRun: () => void start().catch(() => undefined),
                    }}
                    onNewFit={() => make('setups', options, name, true)}
                  />
                )
              }
              picture={<FitBoard look={look} draft={{ ...setup.shown, texts }} shown={ran} />}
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
