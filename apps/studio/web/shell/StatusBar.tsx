// The bar at the foot of the Studio: at its left what the server does,
// which opens what runs, with what stops it (the renders that run long,
// see the server's RenderPool, and the jobs: preparations of data, fits),
// and what ended last; at its right what is under the pointer (put there
// by the picture it is on, see InPlace). Previews of preparations that
// were not kept are left out.
import type { ReactNode } from 'react';
import type { components } from '../api/schema';
import { useCancelRender, useJobs, useProject, useRenders, useStopJob } from '../api/queries';
import type { Connection } from '../api/events.worker';
import { duration, when } from '../components/format';
import { Button } from '../components/ui/basics';
import { DropPanel } from '../components/ui/overlays';
import { Place } from '../components/ui/places';
import { useStudio } from '../studio';

type Job = components['schemas']['JobInfo'];

// How many of the jobs that ended it lists
const ENDED = 8;

export function StatusBar({ connection }: { connection: Connection | null }) {
  const renders = useRenders().data ?? [];
  const jobs = (useJobs().data ?? []).filter((job) => !job.preview);
  const cancel = useCancelRender();
  const stop = useStopJob();
  const { nameOf, openerOf } = useJobTexts();
  const running = jobs.filter((job) => job.state === 'running');
  const waiting = jobs.filter((job) => job.state === 'queued');
  const ended = jobs
    .filter((job) => job.ended !== null)
    .sort((a, b) => b.ended!.localeCompare(a.ended!))
    .slice(0, ENDED);
  const off = connection === 'disconnected' || connection === 'refused';
  // (a render that has not started waits, as a job does)
  const active = running.length + renders.filter((render) => render.stage !== 'waiting').length;
  const queued = waiting.length + renders.filter((render) => render.stage === 'waiting').length;
  const counts = [active && `${active} running`, queued && `${queued} waiting`].filter(Boolean).join(', ');
  const text = off ? 'not connected' : active + queued === 1 && running.length === 1 ? `${nameOf(running[0])}: running` : counts || 'nothing running';
  return (
    <footer className="status-bar">
      <DropPanel
        title="What the server is doing"
        position="top-start"
        width={400}
        buttonClass="bar-button status-activity"
        className="activity"
        target={
          <>
            <span className="dot" data-state={off ? 'off' : active ? 'run' : 'ok'} />
            {text}
          </>
        }
      >
        {(close) => {
          const open = (job: Job) => {
            const opener = openerOf(job);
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
                  <ActivityLine key={render.id} name={`Render of ${render.what}`} when={`${render.stage}, ${duration(render.elapsed)}`} act="Cancel" onAct={() => cancel.mutate(render.id)} />
                ))}
                {running.map((job) => (
                  <ActivityLine key={job.id} name={nameOf(job)} when={`since ${when(job.started!)}`} onOpen={open(job)} act="Stop" onAct={() => stop.mutate({ id: job.id })} />
                ))}
                {waiting.map((job) => (
                  <ActivityLine key={job.id} name={nameOf(job)} when="waiting" onOpen={open(job)} act="Remove" onAct={() => stop.mutate({ id: job.id })} />
                ))}
              </ActivityList>
              {ended.length > 0 && (
                <ActivityList title="Ended">
                  {ended.map((job) => (
                    <ActivityLine key={job.id} name={nameOf(job)} state={job.state} when={when(job.ended!)} onOpen={open(job)} />
                  ))}
                </ActivityList>
              )}
            </>
          );
        }}
      </DropPanel>
      <Place name="readout" className="status-readout" />
    </footer>
  );
}

function ActivityList({ title, empty = false, children }: { title: string; empty?: boolean; children: ReactNode }) {
  return (
    <section>
      <h3>{title}</h3>
      {empty ? <p>Nothing</p> : <ul>{children}</ul>}
    </section>
  );
}

// What runs, waits or ended: its name, how it ended, when, and what opens
// it (none: nothing does) and stops it (act: its word)
function ActivityLine({ name, state, when, onOpen, act, onAct }: { name: string; state?: Job['state']; when: string; onOpen?: (() => void) | null; act?: string; onAct?: () => void }) {
  return (
    <li>
      <button type="button" className="activity-job" disabled={!onOpen} onClick={onOpen ?? undefined}>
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

// How a job is called (the run of a fit by its fit and its number, once it
// has one; another by its task and the file it works on), and what opens it
// (null: a job of no screen of the open project)
function useJobTexts() {
  const { project, go } = useStudio();
  const info = useProject(project).data;
  const runs = info?.runs ?? [];
  const nameOf = (job: Job): string => {
    const file = typeof job.options.config === 'string' ? job.options.config : Object.values(job.options).find((value) => typeof value === 'string');
    // (a block by its name, which can have folders; a file by its own)
    const name = typeof file === 'string' ? file.replace(/^(.*\/)?setups\//, '').replace(/\.(yaml|json)$/, '') : '';
    const run = runOf(job);
    if (run) return `${run.setup}, run ${run.number}`;
    return job.task === 'fit' ? name : `${{ prep: 'Prepare', eval: 'Evaluate', resume: 'Resume' }[job.task] ?? job.task} ${name}`;
  };
  const runOf = (job: Job) => {
    const path = job.run ?? (job.task === 'resume' ? job.options.output_dir : null);
    return path === null ? undefined : runs.find((run) => run.path === path);
  };
  const openerOf = (job: Job): (() => void) | null => {
    const run = runOf(job);
    return run && info?.pieces.setups?.includes(run.setup) ? () => go({ kind: 'block', folder: 'setups', name: run.setup, run: run.number }) : null;
  };
  return { nameOf, openerOf };
}
