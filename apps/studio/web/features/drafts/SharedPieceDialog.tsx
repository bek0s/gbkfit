// What is asked as a piece that several others use is saved (e.g. a galaxy
// of several fits): to change it in all of them, or to save it as a new
// one, which leaves them as they are. They are listed, with what becomes
// of the runs of the fits.
import { kindOfFolder, pieceCountsText } from '@/entities/project/pieceKinds';
import { useRuns } from '@/entities/run/queries';
import { hasResult, isGoing } from '@/entities/run/states';
import { inSentence } from '@/shared/lib/format';
import { Button } from '@/shared/ui/button/Button';
import { FormDialog } from '@/shared/ui/overlay/Dialog';
import { DialogList } from '@/shared/ui/overlay/DialogList';
import { Named } from '@/shared/ui/text/Named';
import type { SharedAnswer, SharedPiece } from './questions';

export function SharedPieceDialog({
  project,
  piece: { folder, name, users, locksRuns },
  onAnswer,
}: {
  project: string;
  piece: SharedPiece;
  onAnswer: (answer: SharedAnswer | null) => void;
}) {
  const kind = inSentence(kindOfFolder(folder).one);
  const stateOf = useFitStates(project, locksRuns);
  return (
    <FormDialog
      title={
        <>
          <Named>{name}</Named> is used by {pieceCountsText(users)}
        </>
      }
      action={`Save in all ${users.length}`}
      others={<Button onClick={() => onAnswer('new')}>Save as new {kind}</Button>}
      onSubmit={() => onAnswer('all')}
      onClose={() => onAnswer(null)}
    >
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
            user.folder === 'setups'
              ? stateOf(user.name)
              : inSentence(kindOfFolder(user.folder).one),
        }))}
      />
    </FormDialog>
  );
}

// Whether a fit has results, in words ('' until known), and if the save
// locks its runs, that it cannot run again (see useSharedChanges: its runs
// share their data and their model)
function useFitStates(project: string, locksRuns: boolean): (fit: string) => string {
  const all = useRuns(project);
  return (name) => {
    if (all === undefined) return '';
    const runs = all.filter((run) => run.setup === name);
    const going = runs.some(isGoing);
    if (!going && !runs.some(hasResult)) return 'no results yet';
    return `${going ? 'running' : 'has results'}${locksRuns ? ': cannot run again' : ''}`;
  };
}
