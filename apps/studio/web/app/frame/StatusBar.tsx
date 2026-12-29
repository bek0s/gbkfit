// The bar at the foot of the Studio: at its left what is running, which
// opens it, with what stops it (the renders that run long, see the server's
// RenderPool; the runs, whoever started them, see its RunWatch; the jobs
// without a run yet; and the preparations of data), and what ended last; at
// its right the selection of a map and what is under the pointer (put there
// by the picture they are on, see InPlace). Previews of preparations that
// were not kept are left out.
import { useMutation, useQuery } from '@tanstack/react-query';
import type { ReactNode } from 'react';
import { go, usePlace } from '@/entities/project/place';
import { call } from '@/shared/api/client';
import type { JobInfo, Preparation } from '@/shared/api/contract';
import { useJobs, useProject, useRunning, useStopJob, useStopRun } from '@/shared/api/queries';
import { preparationsQuery, rendersQuery } from '@/shared/api/streamed';
import { duration, when } from '@/shared/lib/format';
import { Button } from '@/shared/ui/button/Button';
import { DropPanel } from '@/shared/ui/overlay/DropPanel';
import { Place } from '@/shared/ui/slots';
import type { Connection } from '../snapshot';

type Job = JobInfo;

// How many of what ended it lists
const ENDED = 8;

export function StatusBar({ connection }: { connection: Connection | null }) {
  const renders = useQuery(rendersQuery).data ?? [];
  const preparations = (useQuery(preparationsQuery).data ?? []).filter((one) => !one.is_preview);
  const jobs = useJobs().data ?? [];
  const runs = useRunning();
  const stopRender = useMutation({
    mutationFn: (id: string) => call('post', '/renders/{id}/stop', { path: { id } }),
  });
  const stopPreparation = useMutation({
    mutationFn: (id: string) => call('post', '/preparations/{id}/stop', { path: { id } }),
  });
  const stop = useStopJob();
  const stopRun = useStopRun();
  const { nameOf, runName, openerOf } = useJobTexts();
  const starting = jobs.filter(
    (job) => job.state === 'running' && !runs.some(({ run }) => run === job.run),
  );
  const waiting = jobs.filter((job) => job.state === 'queued');
  const preparing = preparations.filter(({ state }) => state === 'running');
  const toPrepare = preparations.filter(({ state }) => state === 'queued');
  const ended = [
    ...jobs.map((job) => ({ ...job, name: nameOf(job), run: runOf(job) })),
    ...preparations.map((one) => ({ ...one, name: nameOfPreparation(one), run: null })),
  ]
    .filter((one) => one.ended !== null)
    .sort((a, b) => Date.parse(b.ended!) - Date.parse(a.ended!))
    .slice(0, ENDED);
  const off = connection === 'disconnected' || connection === 'refused';
  // (a render that has not started waits, as a job does)
  const active =
    runs.length +
    starting.length +
    preparing.length +
    renders.filter((render) => render.stage !== 'waiting').length;
  const queued =
    waiting.length +
    toPrepare.length +
    renders.filter((render) => render.stage === 'waiting').length;
  const counts = [active && `${active} running`, queued && `${queued} waiting`]
    .filter(Boolean)
    .join(', ');
  const [only] = [
    ...runs.map(({ run }) => runName(run)),
    ...starting.map(nameOf),
    ...preparing.map(nameOfPreparation),
  ];
  const text = off
    ? 'not connected'
    : active + queued === 1 && only
      ? `${only}: running`
      : counts || 'nothing running';
  return (
    <footer className="status-bar">
      <DropPanel
        label="What is running"
        position="top-start"
        width={400}
        className="activity"
        target={
          <Button kind="bare" className="status-activity" title="What is running">
            <span className="dot" data-state={off ? 'off' : active ? 'run' : 'ok'} />
            {text}
          </Button>
        }
      >
        {(close) => {
          const open = (run: string | null) => {
            const opener = openerOf(run);
            return (
              opener &&
              (() => {
                close();
                opener();
              })
            );
          };
          return (
            <>
              <ActivityList title="Running" empty={active + queued === 0}>
                {renders.map((render) => (
                  <ActivityLine
                    key={render.id}
                    name={`Render of ${render.title}`}
                    when={`${render.stage}, ${duration((Date.now() - Date.parse(render.started)) / 1000)}`}
                    act="Cancel"
                    onAct={() => stopRender.mutate(render.id)}
                  />
                ))}
                {runs.map(({ run, created }) => (
                  <ActivityLine
                    key={run}
                    name={runName(run)}
                    when={
                      stopRun.error && stopRun.variables.run === run
                        ? stopRun.error.message
                        : `since ${when(created)}`
                    }
                    onOpen={open(run)}
                    act="Stop"
                    onAct={() => stopRun.mutate({ run })}
                  />
                ))}
                {starting.map((job) => (
                  <ActivityLine
                    key={job.id}
                    name={nameOf(job)}
                    when={`since ${when(job.started!)}`}
                    onOpen={open(runOf(job))}
                    act="Stop"
                    onAct={() => stop.mutate(job.id)}
                  />
                ))}
                {preparing.map((one) => (
                  <ActivityLine
                    key={one.id}
                    name={nameOfPreparation(one)}
                    when={`since ${when(one.started!)}`}
                    act="Stop"
                    onAct={() => stopPreparation.mutate(one.id)}
                  />
                ))}
                {waiting.map((job) => (
                  <ActivityLine
                    key={job.id}
                    name={nameOf(job)}
                    when="waiting"
                    onOpen={open(runOf(job))}
                    act="Remove"
                    onAct={() => stop.mutate(job.id)}
                  />
                ))}
                {toPrepare.map((one) => (
                  <ActivityLine
                    key={one.id}
                    name={nameOfPreparation(one)}
                    when="waiting"
                    act="Remove"
                    onAct={() => stopPreparation.mutate(one.id)}
                  />
                ))}
              </ActivityList>
              {ended.length > 0 && (
                <ActivityList title="Ended">
                  {ended.map(({ id, name, state, ended: at, run }) => (
                    <ActivityLine
                      key={id}
                      name={name}
                      state={state}
                      when={when(at!)}
                      onOpen={open(run)}
                    />
                  ))}
                </ActivityList>
              )}
            </>
          );
        }}
      </DropPanel>
      <Place name="selection" className="status-selection" />
      <Place name="readout" className="status-readout" />
    </footer>
  );
}

function ActivityList({
  title,
  empty = false,
  children,
}: {
  title: string;
  empty?: boolean;
  children: ReactNode;
}) {
  return (
    <section>
      <h3>{title}</h3>
      {empty ? <p>Nothing</p> : <ul>{children}</ul>}
    </section>
  );
}

// What runs, waits or ended: its name, how it ended, when, and what opens
// it (none: nothing does) and stops it (act: its word)
function ActivityLine({
  name,
  state,
  when,
  onOpen,
  act,
  onAct,
}: {
  name: string;
  state?: Job['state'];
  when: string;
  onOpen?: (() => void) | null;
  act?: string;
  onAct?: () => void;
}) {
  return (
    <li>
      <button
        type="button"
        className="activity-job"
        disabled={!onOpen}
        onClick={onOpen ?? undefined}
      >
        <b>{name}</b>
        {state && <em data-state={state}>{state === 'complete' ? 'done' : state}</em>}
        <small>{when}</small>
      </button>
      {act && (
        <Button kind="small" onClick={onAct}>
          {act}
        </Button>
      )}
    </li>
  );
}

// How a preparation is called: by its file of data, or the first of its maps
function nameOfPreparation({ options }: Preparation): string {
  const [data] = [options.file_d].flat() as (string | { file: string })[];
  const file = typeof data === 'string' ? data : data.file;
  return `Prepare ${file.split('/').pop()}`;
}

// The run of a job: that it makes, or that it resumes (null: none yet)
function runOf(job: Job): string | null {
  return job.run ?? (job.task === 'resume' ? (job.options.output_dir as string) : null);
}

// How a run is called (by its fit and its number), and a job (by its run,
// once it has one; else by its task and its fit), and what opens a run
// (null: one of no fit of the open project)
function useJobTexts() {
  const { project } = usePlace();
  const info = useProject(project).data;
  // (its folder: that of the runs of its project, its fit, its number)
  const runName = (run: string) =>
    run.replace(/^(.*\/)?runs\//, '').replace(/\/(\d+)$/, ', run $1');
  const nameOf = (job: Job): string => {
    const run = runOf(job);
    if (run !== null) return runName(run);
    // (a block by its name, which can have folders)
    const name = (job.options.config as string)
      .replace(/^(.*\/)?setups\//, '')
      .replace(/\.(yaml|json)$/, '');
    return job.task === 'fit' ? name : `Evaluate ${name}`;
  };
  const openerOf = (path: string | null): (() => void) | null => {
    const run = info?.runs.find((one) => one.path === path);
    return run && info?.pieces.setups?.includes(run.setup)
      ? () => go({ kind: 'block', folder: 'setups', name: run.setup, run: run.number })
      : null;
  };
  return { nameOf, runName, openerOf };
}
