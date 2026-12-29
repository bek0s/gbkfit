// What is asked as a block that several others use is saved (e.g. a galaxy
// of several fits): to change it in all of them, or to save it as a new
// one, which leaves them as they are. They are listed, with what becomes
// of the runs of the fits.
import { isGoing, runsOf } from '@/entities/fit/runs';
import type { Block } from '@/entities/project/links';
import { countsText, kindOf } from '@/entities/project/sections';
import { useStudio, type Sharing } from '@/entities/project/studio';
import { useJobs, useProject, useRunningPaths, useRunsWithResults } from '@/shared/api/queries';
import { inSentence } from '@/shared/lib/format';
import { Button, Named } from '@/shared/ui/button/buttons';
import { Dialog, DialogList } from '@/shared/ui/overlay/overlays';

export function AskShared() {
  const { project, sharing } = useStudio();
  return (
    project !== null && sharing !== null && <SharedDialog project={project} sharing={sharing} />
  );
}

function SharedDialog({ project, sharing }: { project: string; sharing: Sharing }) {
  const { folder, name, users, locksRuns, answer } = sharing;
  const kind = inSentence(kindOf(folder));
  const stateOf = useFitStates(project, users, locksRuns);
  return (
    <Dialog
      title={
        <>
          <Named>{name}</Named> is used by {countsText(users)}
        </>
      }
      onClose={() => answer(null)}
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
            note: user.folder === 'setups' ? stateOf(user.name) : inSentence(kindOf(user.folder)),
          }))}
        />
        <div className="dialog-actions">
          <Button onClick={() => answer(null)}>Cancel</Button>
          <Button onClick={() => answer('new')}>Save as new {kind}</Button>
          <Button kind="primary" onClick={() => answer('all')}>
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
  users: Block[],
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
