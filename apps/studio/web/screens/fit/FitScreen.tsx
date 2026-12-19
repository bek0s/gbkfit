// The screen of a fit: a setup of the project (setups/<name>), with its
// fitter. Its sheet is what the next run fits (see Recipe), in two tabs:
// its recipe (the galaxies, lenses and observations it puts together, each
// observation with its data, and its fitter) and its parameters (each with
// the layer it comes from; the edits go to the fit's own). Its picture is its runs (see Runs): a strip of them, oldest
// first, and the next run at its end (see Start: the checks of the
// recipe, and the model at its starts against the data). The recipe is
// edited as a draft, described by the library as it settles, and saved
// as a whole (with undo and redo, see SaveControls); Run saves it, and
// queues a run of it on the server.
import { upperFirst, useDebouncedValue } from '@mantine/hooks';
import { useCallback, useMemo, useState, type ReactNode } from 'react';
import { useBlockPath, usePiece, useSchema, useSetupDescription, useSetupStartChi2, useSubmitJob, useUpdateBlock } from '../../api/queries';
import { isObject, titleOf, type Defs } from '../../components/SchemaForm';
import { significant } from '../../components/format';
import { useEdits } from '../../components/history';
import { Button } from '../../components/ui/basics';
import { hasError, ProblemCounter, ProblemsProvider, problemText, type Problem as FieldProblem } from '../../components/Problems';
import { SheetLayout } from '../../components/ui/sheet';
import { useBlockHead } from '../../shell/BlockMenu';
import { SaveControls, ScreenHead } from '../../shell/ScreenHead';
import { useStudio } from '../../studio';
import { useUnsaved } from '../editing';
import { settingOf, valueAt, withValues } from '../galaxy/params';
import { asParam } from './FitParams';
import { FitSheet, type SetupParam } from './Recipe';
import { itemsOf, withOwnProperty, type Options } from './recipe';
import { RunCard, RunPage, useFitRuns } from './Runs';
import { StartView } from './Start';

// The draft of a setup: as saved, or as edited
function useSetupDraft(path: string) {
  const piece = usePiece(path);
  const update = useUpdateBlock();
  const saved = useMemo(() => (isObject(piece.data) ? piece.data : undefined), [piece.data]);
  const edits = useEdits(saved);
  const edited = edits.value;
  const state = edited ?? saved;
  const dirty = edited !== null && JSON.stringify(edited) !== JSON.stringify(saved);
  const { set } = edits;
  const edit = useCallback((change: (setup: Options) => Options) => set((current) => change(current ?? saved ?? {})), [saved, set]);
  const save = useCallback(async () => {
    if (!dirty || edited === null) return;
    await update.mutateAsync({ path, content: edited });
    edits.settle(edited);
  }, [dirty, edited, path, update, edits]);
  return {
    state,
    saved,
    loaded: saved !== undefined,
    error: piece.error,
    dirty,
    edit,
    save,
    revert: () => set(null),
    undo: edits.undo,
    redo: edits.redo,
    canUndo: edits.canUndo,
    canRedo: edits.canRedo,
    saving: update.isPending,
    saveError: update.error,
  };
}

export type SetupDraft = ReturnType<typeof useSetupDraft>;

export function FitScreen({ name }: { name: string }) {
  const { project } = useStudio();
  const root = project ?? '.';
  const path = useBlockPath(root, 'setups', name);
  const draft = useSetupDraft(path);
  const head = useBlockHead(root, 'setups', name);
  useUnsaved(draft.dirty);
  // (described by the library as it settles)
  const [settled] = useDebouncedValue(draft.state, 300);
  const description = useSetupDescription(path, settled);
  const params = (description.data?.parameters ?? []) as unknown as SetupParam[];
  const problems = useMemo(() => description.data?.problems ?? [], [description.data]);
  // (each at the field that fixes it, see components/Problems)
  const shownProblems = useMemo<FieldProblem[]>(() => problems.map((p) => ({ ...p, message: problemText(p.message) })), [problems]);
  const samplings = description.data?.observations ?? [];
  const dataErrors = description.data?.errors ?? [];
  // (the run shown: by its key, or the id of its job; null: the next one)
  const [shown, setShown] = useState<string | null>(null);
  const submit = useSubmitJob();
  const defs = useSchema().data?.$defs as Defs | undefined;
  const errors = hasError(problems);
  // (why the library cannot fit it, e.g. no data; null if it can)
  const refusal = description.data?.fit_refusal ?? null;
  const run = async () => {
    if (draft.dirty) await draft.save();
    const job = await submit.mutateAsync({ task: 'fit', options: { config: path }, preview: false });
    setShown(job.id);
  };
  // (the best values of a run as the starts of the free parameters: in the
  // fit's own layer, their ranges kept; of a vector, its elements fitted
  // (e.g. 'vrot[3]') each its own, the others as they were; elements set
  // apart (e.g. 'vrot[0:3]') are left as they are)
  const startFrom = (values: Record<string, number>) =>
    draft.edit((s) =>
      params.reduce((next, p) => {
        const property = p.properties[p.name];
        const value = values[p.name];
        if (value !== undefined) return withOwnProperty(next, p.name, isObject(property) ? { ...property, value } : { value });
        const best = Array.from({ length: p.size }, (_, i) => values[`${p.name}[${i}]`]);
        const setting = settingOf(p.properties, asParam(p));
        if (setting.kind !== 'free' || best.every((v) => v === undefined)) return next;
        const starts = best.map((v, i) => v ?? valueAt(setting.values, i) ?? 0);
        return withOwnProperty(next, p.name, withValues(property, asParam(p), starts, false));
      }, s),
    );
  if (project === null) return null;
  const setup = draft.state;
  const observations = setup ? itemsOf(setup, 'observations').length : 0;
  const fitter = setup?.fitter;
  const fitterText = typeof fitter === 'string' ? fitter : isObject(fitter) && typeof fitter.type === 'string' ? titleOf(defs, 'fitter', fitter.type) : 'no fitter';
  return (
    <ProblemsProvider problems={shownProblems}>
    <section className="screen fx-screen">
      <ScreenHead
        up="fit"
        tags={[`${observations} ${observations === 1 ? 'observation' : 'observations'}`, fitterText]}
        title={head.title}
      >
        <ProblemCounter />
        <SaveControls saving={draft} primary={false} />
        {submit.error && <span className="error">{submit.error.message}</span>}
        <Button
          kind="primary"
          disabled={!setup || errors || refusal !== null || description.isPending || submit.isPending}
          title={errors ? 'The recipe has an error (see Before it runs)' : refusal !== null ? upperFirst(refusal) : 'Saves the recipe, and runs it on the server (it waits if the server is busy)'}
          onClick={() => void run()}
        >
          Run
        </Button>
        {head.menu}
      </ScreenHead>
      {draft.error && <p className="error screen-error">{draft.error.message}</p>}
      {!draft.loaded || !setup ? (
        <p className="note screen-error">Reading the fit…</p>
      ) : (
        <SheetLayout
          className="fx-body"
          width={420}
          sheet={<FitSheet project={project} path={path} setup={setup} draft={draft} params={params} samplings={samplings} errors={dataErrors} described={description.isSuccess && !description.isPlaceholderData} />}
          picture={
            <FitPicture project={project} name={name} path={path} shown={shown} onShow={setShown} onStarts={startFrom} edited={draft.dirty} setup={settled}>
              <StartView path={path} setup={settled} params={params} problems={problems} pending={description.isPending} failed={description.error?.message ?? null} />
            </FitPicture>
          }
        />
      )}
    </section>
    </ProblemsProvider>
  );
}

// The picture of a fit: the strip of its runs and the next run, and the
// one shown (the next one: its checks and start, given)
function FitPicture({
  project,
  name,
  path,
  shown,
  onShow,
  onStarts,
  edited,
  setup,
  children,
}: {
  project: string;
  name: string;
  path: string;
  shown: string | null;
  onShow: (key: string | null) => void;
  onStarts: (values: Record<string, number>) => void;
  // (whether the recipe has edits not saved)
  edited: boolean;
  // (the recipe as the next run shows it)
  setup: Options | undefined;
  children: ReactNode;
}) {
  const entries = useFitRuns(project, name, path);
  // (as the board of the next run evaluated it)
  const startChi2 = useSetupStartChi2(path, setup);
  const current = shown === null ? undefined : entries.find((entry) => entry.key === shown || entry.job?.id === shown);
  return (
    <div className="fx-picture">
      <ol className="fx-runs-strip" aria-label="The runs of the fit">
        {entries.map((entry) => (
          <RunCard key={entry.key} entry={entry} current={entry === current} onOpen={() => onShow(entry.key)} />
        ))}
        <li className="fx-strip-next">
          <button aria-current={current === undefined || undefined} onClick={() => onShow(null)}>
            <span className="fx-strip-top">
              <span className="fx-strip-title">{entries.length ? 'Next run' : 'First run'}</span>
            </span>
            <span className="fx-strip-glance">{startChi2 === null ? 'at its starts · checks' : `at its starts · χ²ᵣ ${significant(startChi2, 3)}`}</span>
            <span className="fx-strip-glance">{edited ? 'recipe edited, not saved' : 'recipe saved'}</span>
          </button>
        </li>
      </ol>
      {current ? <RunPage key={current.key} project={project} entry={current} onStarts={onStarts} /> : children}
    </div>
  );
}
