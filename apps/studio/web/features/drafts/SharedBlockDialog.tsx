// What is asked as a block that several others use is saved (e.g. a galaxy
// of several fits): to change it in all of them, or to save it as a new
// one, which leaves them as they are. They are listed, with what becomes
// of the runs of the fits.
import { isGoing, runsOf } from '@/entities/fit/runs';
import { countsText, kindOf } from '@/entities/project/blockKinds';
import type { Reference } from '@/entities/project/links';
import { useJobs, useProject, useRunningPaths, useRunsWithResults } from '@/shared/api/queries';
import { inSentence } from '@/shared/lib/format';
import { Button } from '@/shared/ui/button/Button';
import { Dialog, DialogList } from '@/shared/ui/overlay/overlays';
import { Named } from '@/shared/ui/text/Named';
import type { SharedAnswer, SharedBlock } from './questions';

export function SharedBlockDialog({
  project,
  block: { folder, name, users, locksRuns },
  onAnswer,
}: {
  project: string;
  block: SharedBlock;
  onAnswer: (answer: SharedAnswer | null) => void;
}) {
  const kind = inSentence(kindOf(folder).one);
  const stateOf = useFitStates(project, users, locksRuns);
  return (
    <Dialog
      title={
        <>
          <Named>{name}</Named> is used by {countsText(users)}
        </>
      }
      onClose={() => onAnswer(null)}
    >
      <div className="dialog-form">
        <p>
          Saving it changes the {kind} in all of them. To keep them as they are, save it as a new{' '}
          {kind}.
        </p>
        <DialogList
          label="What uses it"
          items={users.map((user) => ({
            key: `${user.folder}/${user.name}`,
            name: user.name,
            note:
              user.folder === 'setups' ? stateOf(user.name) : inSentence(kindOf(user.folder).one),
          }))}
        />
        <div className="dialog-actions">
          <Button onClick={() => onAnswer(null)}>Cancel</Button>
          <Button onClick={() => onAnswer('new')}>Save as new {kind}</Button>
          <Button kind="primary" onClick={() => onAnswer('all')}>
            Save in all {users.length}
          </Button>
        </div>
      </div>
    </Dialog>
  );
}

// Whether each of the fits among the users has results, in words ('' until
// known), and if the save locks its runs, that it cannot run again (see
// useSharedChanges: its runs share their data and their model)
function useFitStates(
  project: string,
  users: Reference[],
  locksRuns: boolean,
): (fit: string) => string {
  const info = useProject(project).data;
  const jobs = useJobs().data ?? [];
  const running = useRunningPaths();
  const fits = users
    .filter((user) => user.folder === 'setups')
    .map(({ name }) => ({
      name,
      runs: runsOf(info?.runs ?? [], jobs, running, name, info?.files?.setups?.[name] ?? ''),
    }));
  const results = useRunsWithResults(
    fits.flatMap(({ runs }) => runs.flatMap(({ run }) => run ?? [])),
  );
  return (name) => {
    const runs = fits.find((fit) => fit.name === name)?.runs ?? [];
    const going = runs.some(isGoing);
    const known = runs.map(({ run }) => (run === null ? false : results.get(run)));
    if (!going && !known.includes(true)) return known.includes(undefined) ? '' : 'no results yet';
    return `${going ? 'running' : 'has results'}${locksRuns ? ': cannot run again' : ''}`;
  };
}
