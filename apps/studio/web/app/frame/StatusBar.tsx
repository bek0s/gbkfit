// The bar at the foot of the Studio: at its left what is running, which
// opens it, with what stops it (the renders that run long, see the server's
// RenderPool; the runs of fits, whoever started them; and the preparations
// of data), and what ended last; at its right the selection of a map and
// what is under the pointer (put there by the picture they are on, see
// InPlace). Previews of preparations that were not kept are left out.
import { useInterval } from '@mantine/hooks';
import { useMutation, useQuery } from '@tanstack/react-query';
import { useState, type ReactNode } from 'react';
import { go, usePlace } from '@/entities/project/place';
import { useProject } from '@/entities/project/queries';
import { useStopRun } from '@/entities/run/queries';
import { isGoing } from '@/entities/run/states';
import { call } from '@/shared/api/client';
import type { Preparation, Run } from '@/shared/api/contract';
import { preparationsQuery, recentRunsQuery, rendersQuery } from '@/shared/api/streamed';
import { duration, when } from '@/shared/lib/format';
import { Button } from '@/shared/ui/button/Button';
import { DropPanel } from '@/shared/ui/overlay/DropPanel';
import { Place } from '@/shared/ui/slots';
import type { Connection } from '../snapshot';
import styles from './StatusBar.module.css';

// How many of what ended it lists
const ENDED = 8;

export function StatusBar({ connection }: { connection: Connection | null }) {
  const renders = useQuery(rendersQuery).data ?? [];
  const preparations = (useQuery(preparationsQuery).data ?? []).filter((one) => !one.is_preview);
  const runs = useQuery(recentRunsQuery).data ?? [];
  const stopRender = useMutation({
    mutationFn: (id: string) =>
      call('post', '/renders/{render_id}/stop', { path: { render_id: id } }),
  });
  const stopPreparation = useMutation({
    mutationFn: (id: string) =>
      call('post', '/preparations/{preparation_id}/stop', { path: { preparation_id: id } }),
  });
  const stopRun = useStopRun();
  const openerOf = useRunOpener();
  const running = runs
    .filter((run) => isGoing(run) && run.state !== 'queued')
    .sort((a, b) => Date.parse(a.created) - Date.parse(b.created));
  const waiting = runs.filter(({ state }) => state === 'queued').sort((a, b) => a.order - b.order);
  const preparing = preparations.filter(({ state }) => state === 'running');
  const toPrepare = preparations.filter(({ state }) => state === 'queued');
  const ended = [
    ...runs.flatMap((run) =>
      'updated' in run
        ? [{ key: run.id, name: nameOf(run), state: run.state, ended: run.updated, run }]
        : [],
    ),
    ...preparations.flatMap((one) =>
      one.ended === null
        ? []
        : [
            {
              key: one.id,
              name: nameOfPreparation(one),
              state: one.state,
              ended: one.ended,
              run: null,
            },
          ],
    ),
  ]
    .sort((a, b) => Date.parse(b.ended) - Date.parse(a.ended))
    .slice(0, ENDED);
  const off = connection === 'disconnected' || connection === 'refused';
  // (a render that has not started waits, as a run does)
  const active =
    running.length +
    preparing.length +
    renders.filter((render) => render.stage !== 'waiting').length;
  const queued =
    waiting.length +
    toPrepare.length +
    renders.filter((render) => render.stage === 'waiting').length;
  const counts = [active && `${active} running`, queued && `${queued} waiting`]
    .filter(Boolean)
    .join(', ');
  const [only] = [...running.map(nameOf), ...preparing.map(nameOfPreparation)];
  const text = off
    ? 'not connected'
    : active + queued === 1 && only
      ? `${only}: running`
      : counts || 'nothing running';
  return (
    <footer className={styles.bar}>
      <DropPanel
        label="What is running"
        position="top-start"
        width={400}
        className={styles.list}
        target={
          <Button kind="bare" className={styles.activity} title="What is running">
            <span className={styles.dot} data-state={off ? 'off' : active ? 'run' : 'ok'} />
            {text}
          </Button>
        }
      >
        {(close) => {
          const open = (run: Run | null) => {
            const opener = run && openerOf(run);
            return (
              opener &&
              (() => {
                close();
                opener();
              })
            );
          };
          // Why one was not stopped (null: it was not asked to, or is being)
          const failed = {
            render: (id: string) => whyNot(stopRender, stopRender.variables === id),
            run: ({ id }: Run) => whyNot(stopRun, stopRun.variables?.runId === id),
            preparation: (id: string) => whyNot(stopPreparation, stopPreparation.variables === id),
          };
          return (
            <>
              <ActivityList title="Running" empty={active + queued === 0}>
                {renders.map((render) => (
                  <ActivityLine
                    key={render.id}
                    name={`Render of ${render.title}`}
                    when={
                      failed.render(render.id) ?? (
                        <>
                          {render.stage}, <Elapsed since={render.started} />
                        </>
                      )
                    }
                    act="Cancel"
                    onAct={() => stopRender.mutate(render.id)}
                  />
                ))}
                {running.map((run) => (
                  <ActivityLine
                    key={run.id}
                    name={nameOf(run)}
                    when={failed.run(run) ?? `since ${when(run.created)}`}
                    onOpen={open(run)}
                    act="Stop"
                    onAct={() => stopRun.mutate({ runId: run.id })}
                  />
                ))}
                {preparing.map((one) => (
                  <ActivityLine
                    key={one.id}
                    name={nameOfPreparation(one)}
                    when={failed.preparation(one.id) ?? `since ${when(one.started!)}`}
                    act="Stop"
                    onAct={() => stopPreparation.mutate(one.id)}
                  />
                ))}
                {waiting.map((run) => (
                  <ActivityLine
                    key={run.id}
                    name={nameOf(run)}
                    when={failed.run(run) ?? 'waiting'}
                    onOpen={open(run)}
                    act="Remove"
                    onAct={() => stopRun.mutate({ runId: run.id })}
                  />
                ))}
                {toPrepare.map((one) => (
                  <ActivityLine
                    key={one.id}
                    name={nameOfPreparation(one)}
                    when={failed.preparation(one.id) ?? 'waiting'}
                    act="Remove"
                    onAct={() => stopPreparation.mutate(one.id)}
                  />
                ))}
              </ActivityList>
              {ended.length > 0 && (
                <ActivityList title="Ended">
                  {ended.map(({ key, name, state, ended: at, run }) => (
                    <ActivityLine
                      key={key}
                      name={name}
                      state={state}
                      when={when(at)}
                      onOpen={open(run)}
                    />
                  ))}
                </ActivityList>
              )}
            </>
          );
        }}
      </DropPanel>
      <Place name="selection" className={styles.selection} />
      <Place name="readout" className={styles.readout} />
    </footer>
  );
}

const whyNot = ({ error }: { error: Error | null }, isOfIt: boolean) =>
  isOfIt && error ? error.message : null;

// The time since something started, which goes on while it is shown
function Elapsed({ since }: { since: string }) {
  const [now, setNow] = useState(Date.now);
  useInterval(() => setNow(Date.now()), 1000, { autoInvoke: true });
  return duration((now - Date.parse(since)) / 1000);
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
  state?: Run['state'] | Preparation['state'];
  when: ReactNode;
  onOpen?: (() => void) | null;
  act?: string;
  onAct?: () => void;
}) {
  return (
    <li>
      <button
        type="button"
        className={styles.line}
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

// How a run is called: by its fit and its number
function nameOf({ setup, number }: Run): string {
  return `${setup}, run ${number}`;
}

// What opens a run (null: one of no fit of the open project)
function useRunOpener(): (run: Run) => (() => void) | null {
  const { project } = usePlace();
  const setups = useProject(project).data?.names.setups;
  return (run) =>
    run.project === project && setups?.includes(run.setup)
      ? () => go({ kind: 'block', folder: 'setups', name: run.setup, run: run.number })
      : null;
}
