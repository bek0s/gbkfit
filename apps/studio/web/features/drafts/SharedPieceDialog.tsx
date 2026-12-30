// Asks how to save a piece that several others use, e.g. a galaxy of several fits: change it for
// all of them, or save a new piece and leave the others as they are. The dialog lists the pieces
// that use it, and what the save means for the runs of the fits.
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

// Return a function that says in words whether a fit has results, and whether the save stops it
// from running again. The text is empty until the runs are read. All runs of a fit must have the
// same data and model (see useSharedChanges).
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
