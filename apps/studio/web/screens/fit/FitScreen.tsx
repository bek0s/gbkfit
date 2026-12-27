// The screen of a fit: a setup of the project (setups/<name>), with its
// fitter. Its sheet is what the next run fits (see Recipe), in two tabs:
// its recipe (the galaxies, lenses and observations it puts together, each
// observation with its data, and its fitter) and its parameters (each with
// the layer it comes from; the edits go to the fit's own). Its picture is
// its runs (see Runs): a strip of them, oldest first, and the next run at
// its end (see Start: the checks of the recipe, and the model at its
// starts against the data); the address says the one shown. The recipe is edited as a draft, described by
// the library as it settles, and saved as a whole (with undo and redo,
// see SaveControls); Run saves it, and queues a run of it on the server.
import { upperFirst, useDebouncedValue } from '@mantine/hooks';
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { useDevices, useSchema, useSetupDescription, useSetupStartChi2, useSubmitJob } from '../../api/queries';
import { isObject, titleOf, type Defs } from '../../components/schema';
import { significant } from '../../components/format';
import { useLast } from '../../components/useLast';
import { Button } from '../../components/ui/basics';
import { hasError, ProblemCounter, ProblemsProvider, problemText, type Problem as FieldProblem } from '../../components/Problems';
import { SheetLayout } from '../../components/ui/sheet';
import { useBlockHead } from '../../shell/BlockMenu';
import { SaveControls, ScreenHead } from '../../shell/ScreenHead';
import { useStudio } from '../../studio';
import { useEditedBlock } from '../editing';
import { settingOf, valueAt, withValues } from '../../components/params';
import { DeviceMenu, deviceRefusal } from './DeviceMenu';
import { asParam } from './FitParams';
import { FitSheet, type SetupParam } from './Recipe';
import { currentProperties, itemsOf, needsSolve, withOwnProperty, withSolves, type Options } from './recipe';
import { FitBoardsProvider } from './Board';
import { DeleteRunDialog, RunCard, RunPage, useFitRuns, type RunEntry } from './Runs';
import { StartView } from './Start';

const NO_PARAMS: SetupParam[] = [];

export function FitScreen({ name }: { name: string }) {
  const { project, showRun } = useStudio();
  const root = project ?? '.';
  const draft = useEditedBlock(root, 'setups', name);
  const { path } = draft;
  const head = useBlockHead(root, 'setups', name, draft);
  // (described by the library as it settles)
  const [settled] = useDebouncedValue(draft.options, 300);
  const description = useSetupDescription(path, settled);
  // (of a recipe that the library cannot set up, as they were before)
  const parameters = description.data?.parameters;
  const described = description.isSuccess && !description.isPlaceholderData && settled === draft.options;
  // (its flux scales that nothing gives a value are solved from the data,
  // as the recipe then says; its checks wait for it to)
  const { options, complete } = draft;
  const unsolved = parameters !== undefined && options !== undefined && (described ? withSolves(options, parameters) !== options : parameters.some(needsSolve));
  useEffect(() => {
    if (described && unsolved) complete((s) => withSolves(s, parameters));
  }, [described, unsolved, parameters, complete]);
  const pending = description.isPending || unsolved;
  const problems = useMemo(() => (pending ? [] : (description.data?.problems ?? [])), [description.data, pending]);
  const params = useLast(parameters?.length === 0 && hasError(problems) ? undefined : parameters) ?? NO_PARAMS;
  // (each at the field that fixes it, see components/Problems)
  // (a fit without galaxies has no parameters: that it needs them says
  // nothing more)
  const bare = settled !== undefined && itemsOf(settled, 'galaxies').length === 0;
  const shownProblems = useMemo<FieldProblem[]>(
    () => problems.filter((p) => !(bare && p.path.length === 1 && p.path[0] === 'params')).map((p) => ({ ...p, message: problemText(p.message) })),
    [problems, bare],
  );
  const samplings = description.data?.observations ?? [];
  const dataErrors = description.data?.errors ?? [];
  // (the run waited for, by the id of its job, once it is queued: it has no
  // number yet, which the address shows it by)
  const [awaited, setAwaited] = useState<string | null>(null);
  const submit = useSubmitJob();
  const defs = useSchema().data?.$defs as Defs | undefined;
  const errors = hasError(problems);
  // (why the library cannot fit it, e.g. no data; null if it can)
  const refusal = description.data?.fit_refusal ?? null;
  // (the machine: null if it has the device that the recipe names)
  const noDevice = deviceRefusal(draft.options ?? {}, useDevices().data);
  // (fails as the errors of the draft and of the job say)
  const run = async () => {
    await draft.save();
    const job = await submit.mutateAsync({ task: 'fit', options: { config: path }, preview: false });
    setAwaited(job.id);
    showRun(null);
  };
  // (the best values of a run as the starts of the free parameters: in the
  // fit's own layer, their ranges kept; of a vector, its elements fitted
  // (e.g. 'vrot[3]') each its own, the others as they were; elements set
  // apart (e.g. 'vrot[0:3]') are left as they are, and a parameter tied
  // or solved since stays so)
  const startFrom = (values: Record<string, number>) =>
    draft.edit((s) => {
      const properties = currentProperties(s, params);
      return params.reduce((next, p) => {
        const property = properties[p.name];
        const setting = settingOf(properties, asParam(p));
        if (setting.kind === 'tied' || setting.kind === 'solved') return next;
        const value = values[p.name];
        if (value !== undefined) return withOwnProperty(next, p.name, isObject(property) ? { ...property, value } : { value });
        const best = Array.from({ length: p.size }, (_, i) => values[`${p.name}[${i}]`]);
        if (setting.kind !== 'free' || best.every((v) => v === undefined)) return next;
        const starts = best.map((v, i) => v ?? valueAt(setting.values, i) ?? 0);
        return withOwnProperty(next, p.name, withValues(property, asParam(p), starts));
      }, s);
    });
  if (project === null) return null;
  const setup = draft.options;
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
        {setup && <DeviceMenu setup={setup} onChange={(driver) => draft.edit((s) => ({ ...s, driver }))} />}
        <Button
          kind="primary"
          disabled={!setup || errors || refusal !== null || noDevice !== null || pending || submit.isPending}
          title={errors ? 'The recipe has an error (see Before it runs)' : refusal !== null ? upperFirst(refusal) : noDevice ? `${noDevice}: choose where it runs` : 'Saves the recipe, and runs it on the server (it waits if the server is busy)'}
          onClick={() => void run().catch(() => undefined)}
        >
          Run
        </Button>
        {head.menu}
      </ScreenHead>
      {draft.error && <p className="error screen-error">{draft.error.message}</p>}
      {!setup ? (
        <p className="note screen-error">Reading the fit…</p>
      ) : (
        <SheetLayout
          className="fx-body"
          width={420}
          sheet={<FitSheet project={project} path={path} setup={setup} draft={draft} params={params} samplings={samplings} errors={dataErrors} described={described} derived={description.data?.derived} jointPriors={description.data?.joint_priors} />}
          picture={
            <FitPicture project={project} name={name} path={path} awaited={awaited} onAwait={setAwaited} onStarts={startFrom} edited={draft.dirty} setup={settled}>
              <StartView path={path} setup={settled} params={params} problems={problems} refusal={refusal ?? noDevice} pending={pending} failed={description.error?.message ?? null} />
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
  awaited,
  onAwait,
  onStarts,
  edited,
  setup,
  children,
}: {
  project: string;
  name: string;
  path: string;
  // (the run shown that has no number yet, by the id of its job)
  awaited: string | null;
  onAwait: (job: string | null) => void;
  onStarts: (values: Record<string, number>) => void;
  // (whether the recipe has edits not saved)
  edited: boolean;
  // (the recipe as the next run shows it)
  setup: Options | undefined;
  children: ReactNode;
}) {
  const { screen, showRun } = useStudio();
  const run = (screen.kind === 'block' ? screen.run : undefined) ?? null;
  const entries = useFitRuns(project, name, path);
  // (as the board of the next run evaluated it)
  const startChi2 = useSetupStartChi2(path, setup);
  const current = entries.find((entry) => (run !== null ? entry.number === run : awaited !== null && entry.job?.id === awaited));
  const [deleting, setDeleting] = useState<(RunEntry & { run: string }) | null>(null);
  // (null: the next one)
  const show = (entry: RunEntry | null) => {
    onAwait(entry?.number === null ? (entry.job?.id ?? null) : null);
    showRun(entry?.number ?? null);
  };
  // (the run waited for has its number: the address takes it)
  const arrived = run === null ? (current?.number ?? null) : null;
  useEffect(() => {
    if (arrived === null) return;
    onAwait(null);
    showRun(arrived, true);
  }, [arrived, onAwait, showRun]);
  return (
    <div className="fx-picture">
      <ol className="fx-runs-strip" aria-label="The runs of the fit">
        {entries.map((entry, i) => (
          <RunCard key={entry.key} entry={entry} since={entries[i - 1]?.run ?? null} current={entry === current} onOpen={() => show(entry)} onDelete={() => entry.run !== null && setDeleting({ ...entry, run: entry.run })} />
        ))}
        <li className="fx-strip-next">
          <button aria-current={current === undefined || undefined} onClick={() => show(null)}>
            <span className="fx-strip-top">
              <span className="fx-strip-title">{entries.length ? 'Next run' : 'First run'}</span>
            </span>
            <span className="fx-strip-glance">{startChi2 === null ? 'at its starts · checks' : `at its starts · χ²ᵣ ${significant(startChi2, 3)}`}</span>
            <span className="fx-strip-glance">{edited ? 'recipe edited, not saved' : 'recipe saved'}</span>
          </button>
        </li>
      </ol>
      <FitBoardsProvider>{current ? <RunPage key={current.key} project={project} entry={current} before={entries[entries.indexOf(current) - 1] ?? null} onStarts={onStarts} /> : children}</FitBoardsProvider>
      {deleting && (
        <DeleteRunDialog
          project={project}
          entry={deleting}
          onClose={() => setDeleting(null)}
          onDeleted={() => {
            setDeleting(null);
            // (the address does not say a run that is gone)
            if (deleting.number === run) showRun(null, true);
          }}
        />
      )}
    </div>
  );
}
