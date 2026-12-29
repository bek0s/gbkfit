// The runs of a fit, over its page: the button of a new run, then the
// runs: the newest, as many as the window is wide, and always the one with
// the lowest χ²ᵣ of those that converged; one that was chosen among the
// others stays beside them until another is. A menu has them all. At its
// end, what compares them.
import { useViewportSize } from '@mantine/hooks';
import { useEffect, useState } from 'react';
import {
  hasConverged,
  nameOf,
  runState,
  useResultGlances,
  type RunEntry,
} from '@/entities/fit/runs';
import { shownRuns } from '@/entities/fit/shownRuns';
import { useRunProgress, useRuns } from '@/shared/api/queries';
import { significant, when, whenBriefly } from '@/shared/lib/format';
import { PlusIcon } from '@/shared/ui/icons/icons';
import { Caret } from '@/shared/ui/icons/signs';
import { Menu } from '@/shared/ui/overlay/Menu';
import { Faint } from '@/shared/ui/text/Faint';
import { CompareRunsMenu } from './CompareRunsMenu';

// How many of the newest runs a window shows, by its width (px)
function roomOf(width: number): number {
  return width >= 1500 ? 5 : width >= 1180 ? 4 : width >= 1000 ? 3 : 2;
}

export function RunsBar({
  project,
  entries,
  current,
  onShow,
}: {
  project: string;
  entries: RunEntry[];
  current: RunEntry | null;
  onShow: (entry: RunEntry | null) => void;
}) {
  const { width } = useViewportSize();
  const folders = entries.map((entry) => entry.run ?? '');
  const manifests = useRuns(folders.filter(Boolean));
  const glances = useResultGlances(folders);
  const runs = entries.map((entry, i) => {
    const manifest =
      entry.run === null ? undefined : manifests[folders.filter(Boolean).indexOf(entry.run)];
    const result = glances[i];
    const state = runState(entry, manifest?.status, result);
    const isGoing = state.state === 'running' || state.state === 'queued';
    const chi2 = isGoing ? null : (result?.chi2 ?? null);
    return {
      key: entry.key,
      entry,
      state,
      isGoing,
      created: manifest?.created ?? entry.job?.created ?? null,
      chi2: chi2 === null ? null : significant(chi2, 4),
      value: chi2,
      isRead: result !== undefined,
      converged: !!result && hasConverged(result),
    };
  });
  // (the last shown of those that the row leaves out)
  const [older, setOlder] = useState<string | null>(null);
  const isOlder =
    current !== null && !shownRuns(runs, roomOf(width), null, null).shown.includes(current.key);
  useEffect(() => {
    if (isOlder) setOlder(current.key);
  }, [isOlder, current]);
  const { shown, lowest, isLowestSaid } = shownRuns(
    runs,
    roomOf(width),
    current?.key ?? null,
    older,
  );
  const textOf = (run: (typeof runs)[number]) =>
    run.chi2 !== null
      ? `χ²ᵣ ${run.chi2}`
      : run.isGoing
        ? run.state.word.toLowerCase()
        : run.isRead
          ? 'no result'
          : '…';
  const ofKey = (key: string) => runs.find((run) => run.key === key)!;
  const fitted = runs.filter((run) => run.value !== null).map((run) => run.entry);
  return (
    <nav className="fit-runs" aria-label="The runs of the fit">
      <button
        type="button"
        className="fit-run fit-new"
        aria-pressed={current === null}
        onClick={() => onShow(null)}
      >
        <PlusIcon />
        <b>New run</b>
      </button>
      {runs.length === 0 && <Faint>No runs yet</Faint>}
      {shown.map(ofKey).map((run) => (
        <button
          key={run.key}
          type="button"
          className="fit-run"
          aria-pressed={run.key === current?.key}
          title={[run.state.word, run.created && when(run.created)].filter(Boolean).join(', ')}
          onClick={() => onShow(run.entry)}
        >
          {/* (its sign, unless it is done with nothing wrong, or not read) */}
          {!['complete', 'unknown'].includes(run.state.state) && (
            <i data-state={run.state.state} aria-hidden="true">
              {run.state.sign}
            </i>
          )}
          <b>{nameOf(run.entry)}</b>
          <span>
            {textOf(run)}
            {run.entry.isRunning && <Progress run={run.entry.run} />}
          </span>
          {isLowestSaid && run.key === lowest && <small>lowest</small>}
        </button>
      ))}
      {runs.length > shown.length && (
        <Menu
          label="All runs"
          width={300}
          entries={runs.toReversed().map((run) => ({
            label: nameOf(run.entry),
            description: [
              textOf(run),
              isLowestSaid && run.key === lowest && 'lowest',
              run.chi2 !== null && run.state.state !== 'complete' && run.state.word.toLowerCase(),
              run.created && whenBriefly(run.created),
            ]
              .filter(Boolean)
              .join(', '),
            current: run.key === current?.key,
            onClick: () => onShow(run.entry),
          }))}
          target={
            <button type="button" className="fit-run">
              <b>All {runs.length} runs</b>
              <Caret />
            </button>
          }
        />
      )}
      {fitted.length > 0 && (
        <span className="fit-runs-end">
          <CompareRunsMenu
            project={project}
            run={current && fitted.includes(current) ? current : null}
            runs={fitted}
          />
        </span>
      )}
    </nav>
  );
}

// How far a running run is, once its length is known (e.g. ', 40%')
function Progress({ run }: { run: string | null }) {
  const report = useRunProgress(run);
  return report?.total ? `, ${Math.floor((100 * (report.done ?? 0)) / report.total)}%` : null;
}
