// The bar at the foot of the Studio.
//
// At the left is what is running. It opens a list of the renders that take long (see RenderPool of
// the server), the runs of fits, whoever started them, and the preparations of data, each with a
// button that stops it, and of what ended last. Previews of preparations that were not kept are
// left out.
//
// At the right are the selection of a map and what is under the pointer. The picture that the
// pointer is on puts them there (see InSlot).
import { useInterval } from '@mantine/hooks';
import { useQuery } from '@tanstack/react-query';
import { useState, type ReactNode } from 'react';
import { useStopPreparation } from '@/entities/dataset/preparations';
import { useStopRender } from '@/entities/evaluation/queries';
import { go, usePageLocation } from '@/entities/location/pageLocation';
import { useProject } from '@/entities/project/queries';
import { runTitle } from '@/entities/run/names';
import { useStopRun } from '@/entities/run/queries';
import { isGoing } from '@/entities/run/states';
import type { Preparation, Run } from '@/shared/api/contract';
import { preparationsQuery, recentRunsQuery, rendersQuery } from '@/shared/api/streamed';
import { duration, when } from '@/shared/lib/format';
import { Button } from '@/shared/ui/button/Button';
import { DropPanel } from '@/shared/ui/overlay/DropPanel';
import { Slot } from '@/shared/ui/slots';
import { ENDED, type Connection } from '../snapshot';
import styles from './StatusBar.module.css';

export function StatusBar({ connection }: { connection: Connection | null }) {
  const renders = useQuery(rendersQuery).data ?? [];
  const preparations = (useQuery(preparationsQuery).data ?? []).filter((one) => !one.is_preview);
  const runs = useQuery(recentRunsQuery).data ?? [];
  const stopRender = useStopRender();
  const stopPreparation = useStopPreparation();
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
        ? [{ key: run.id, name: runTitle(run), state: run.state, ended: run.updated, run }]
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
  // A render that has not started counts as waiting, as a run does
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
  const [only] = [...running.map(runTitle), ...preparing.map(nameOfPreparation)];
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
          // Why each one could not be stopped. Null if it was not asked to stop, or while it stops.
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
                    name={runTitle(run)}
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
                    name={runTitle(run)}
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
      <Slot name="selection" className={styles.selection} />
      <Slot name="readout" className={styles.readout} />
    </footer>
  );
}

const whyNot = ({ error }: { error: Error | null }, isOfIt: boolean) =>
  isOfIt && error ? error.message : null;

// The time since something started. It goes on while it is shown.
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

// A line on something that runs, waits or ended: its name, how it ended and when. `onOpen` opens
// it, if anything can. `act` is the text of the button that stops it.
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

// The name of a preparation, from its data file or the first of its maps
function nameOfPreparation({ options }: Preparation): string {
  const [data] = [options.file_d].flat() as (string | { file: string })[];
  const file = typeof data === 'string' ? data : data.file;
  return `Prepare ${file.split('/').pop()}`;
}

// Gives what opens a run. Null if the run is not of a fit in the open project.
function useRunOpener(): (run: Run) => (() => void) | null {
  const { project } = usePageLocation();
  const setups = useProject(project).data?.names.setups;
  return (run) =>
    run.project === project && setups?.includes(run.setup)
      ? () => go({ kind: 'piece', folder: 'setups', name: run.setup, run: run.number })
      : null;
}
