// The dialogs that ask the user what to do with unsaved edits: when a screen with edits is left
// (see location/pageLocation), and when a save needs a decision (see questions.ts).
import { leaving } from '@/entities/location/pageLocation';
import { useStore } from '@/shared/lib/store';
import { Button } from '@/shared/ui/button/Button';
import { FormDialog } from '@/shared/ui/overlay/Dialog';
import { changedElsewhere, sharedPiece } from './questions';
import { SharedPieceDialog } from './SharedPieceDialog';

export function DraftQuestions({ project }: { project: string }) {
  const left = useStore(leaving.asked);
  const changed = useStore(changedElsewhere.asked);
  const shared = useStore(sharedPiece.asked);
  return (
    <>
      {left && <LeaveDialog onAnswer={left.answer} />}
      {changed && <ChangedDialog onAnswer={changed.answer} />}
      {shared && (
        <SharedPieceDialog project={project} piece={shared.question} onAnswer={shared.answer} />
      )}
    </>
  );
}

function LeaveDialog({ onAnswer }: { onAnswer: (answer: true | null) => void }) {
  return (
    <FormDialog
      title="Leave without saving?"
      action="Leave"
      kind="danger"
      leave="Stay"
      onSubmit={() => onAnswer(true)}
      onClose={() => onAnswer(null)}
    >
      <p>This screen has edits that are not saved. If you leave it, they are lost.</p>
    </FormDialog>
  );
}

function ChangedDialog({
  onAnswer,
}: {
  onAnswer: (answer: 'reload' | 'overwrite' | null) => void;
}) {
  return (
    <FormDialog
      title="Changed elsewhere"
      action="Overwrite"
      kind="danger"
      others={<Button onClick={() => onAnswer('reload')}>Reload</Button>}
      onSubmit={() => onAnswer('overwrite')}
      onClose={() => onAnswer(null)}
    >
      <p>
        It was changed in another tab or program after you opened it. Reload drops your edits;
        Overwrite drops the other changes.
      </p>
    </FormDialog>
  );
}
