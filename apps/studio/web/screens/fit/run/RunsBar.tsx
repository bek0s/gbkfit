// The bar of the runs of a fit, at the top of its page. It starts with the button of a new run.
// Then come the newest runs, as many as the window has room for, and the run with the lowest χ²ᵣ of
// those that can be compared (see meritsOf). A menu has all runs. At the end is the menu that
// compares runs.
//
// A run that is chosen from the menu stays in the bar until another one is chosen there.
import { useViewportSize } from '@mantine/hooks';
import clsx from 'clsx';
import { meritsOf } from '@/entities/run/merits';
import { runLabel } from '@/entities/run/names';
import { hasResult, isGoing, signOf } from '@/entities/run/states';
import { StateSign } from '@/features/fits/RunSign';
import type { AnyRun, FitProgress } from '@/shared/api/contract';
import { significant, when, whenBriefly } from '@/shared/lib/format';
import { useLast } from '@/shared/lib/useLast';
import { PlusIcon } from '@/shared/ui/icons/icons';
import { Caret } from '@/shared/ui/icons/signs';
import { Menu } from '@/shared/ui/overlay/Menu';
import { Faint } from '@/shared/ui/text/Faint';
import { CompareRunsMenu } from './CompareRunsMenu';
import styles from './RunsBar.module.css';
import { shownRuns } from './shownRuns';

// How many of the newest runs the bar has at a width of the window in px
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
  entries: AnyRun[];
  current: AnyRun | null;
  onShow: (entry: AnyRun | null) => void;
}) {
  const { width } = useViewportSize();
  const { compared } = meritsOf(entries);
  const runs = entries.map((entry) => {
    const chi2 = hasResult(entry) ? entry.statistics.reduced_chi2 : null;
    return {
      key: entry.id,
      entry,
      state: signOf(entry),
      created: 'created' in entry ? entry.created : null,
      chi2: chi2 === null ? null : significant(chi2, 4),
      value: chi2,
      isCompared: hasResult(entry) && compared.includes(entry),
    };
  });
  // The last run that was shown of those that the bar leaves out
  const isOlder =
    current !== null && !shownRuns(runs, roomOf(width), null, null).shown.includes(current.id);
  const older = useLast(isOlder ? current.id : undefined) ?? null;
  const { shown, lowest, isLowestSaid } = shownRuns(
    runs,
    roomOf(width),
    current?.id ?? null,
    older,
  );
  const textOf = (run: (typeof runs)[number]) =>
    run.chi2 !== null
      ? `χ²ᵣ ${run.chi2}`
      : isGoing(run.entry)
        ? run.state.word.toLowerCase()
        : 'no result';
  const ofKey = (key: string) => runs.find((run) => run.key === key)!;
  const fitted = runs.filter((run) => run.value !== null).map((run) => run.entry);
  return (
    <nav className={styles.bar} aria-label="The runs of the fit">
      <button
        type="button"
        className={clsx(styles.run, styles.new)}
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
          className={styles.run}
          aria-pressed={run.key === current?.id}
          title={[run.state.word, run.created && when(run.created)].filter(Boolean).join(', ')}
          onClick={() => onShow(run.entry)}
        >
          {/* A run that is complete has no sign */}
          {run.state.state !== 'complete' && <StateSign {...run.state} />}
          <b>{runLabel(run.entry)}</b>
          <span>
            {textOf(run)}
            {'progress' in run.entry && percentOf(run.entry.progress)}
          </span>
          {isLowestSaid && run.key === lowest && <small>lowest</small>}
        </button>
      ))}
      {runs.length > shown.length && (
        <Menu
          label="All runs"
          width={300}
          entries={runs.toReversed().map((run) => ({
            label: runLabel(run.entry),
            description: [
              textOf(run),
              isLowestSaid && run.key === lowest && 'lowest',
              run.chi2 !== null && run.state.state !== 'complete' && run.state.word.toLowerCase(),
              run.created && whenBriefly(run.created),
            ]
              .filter(Boolean)
              .join(', '),
            current: run.key === current?.id,
            onClick: () => onShow(run.entry),
          }))}
          target={
            <button type="button" className={styles.run}>
              <b>All {runs.length} runs</b>
              <Caret />
            </button>
          }
        />
      )}
      {fitted.length > 0 && (
        <span className={styles.end}>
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

// How much of a run is done, e.g. ', 40%'. Null if its length is not known.
function percentOf(report: FitProgress | null): string | null {
  return report?.total ? `, ${Math.floor((100 * (report.done ?? 0)) / report.total)}%` : null;
}
