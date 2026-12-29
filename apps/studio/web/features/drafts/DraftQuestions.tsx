// The dialogs of what is asked as a screen with edits is left (see
// project/place), and as they are saved (see questions.ts).
import { leaving } from '@/entities/project/place';
import { useStore } from '@/shared/lib/store';
import { Button } from '@/shared/ui/button/buttons';
import { Dialog } from '@/shared/ui/overlay/overlays';
import { changedElsewhere, sharedBlock } from './questions';
import { SharedBlockDialog } from './SharedBlockDialog';

export function DraftQuestions({ project }: { project: string }) {
  const left = useStore(leaving.asked);
  const changed = useStore(changedElsewhere.asked);
  const shared = useStore(sharedBlock.asked);
  return (
    <>
      {left && <LeaveDialog onAnswer={left.answer} />}
      {changed && <ChangedDialog onAnswer={changed.answer} />}
      {shared && (
        <SharedBlockDialog project={project} block={shared.question} onAnswer={shared.answer} />
      )}
    </>
  );
}

function LeaveDialog({ onAnswer }: { onAnswer: (answer: true | null) => void }) {
  return (
    <Dialog title="Leave without saving?" onClose={() => onAnswer(null)}>
      <div className="dialog-form">
        <p>This screen has edits that are not saved. If you leave it, they are lost.</p>
        <div className="dialog-actions">
          <Button onClick={() => onAnswer(null)}>Stay</Button>
          <Button kind="danger" onClick={() => onAnswer(true)}>
            Leave
          </Button>
        </div>
      </div>
    </Dialog>
  );
}

function ChangedDialog({
  onAnswer,
}: {
  onAnswer: (answer: 'reload' | 'overwrite' | null) => void;
}) {
  return (
    <Dialog title="Changed elsewhere" onClose={() => onAnswer(null)}>
      <div className="dialog-form">
        <p>
          It was changed in another tab or program after you opened it. Reload drops your edits;
          Overwrite drops the other changes.
        </p>
        <div className="dialog-actions">
          <Button onClick={() => onAnswer(null)}>Cancel</Button>
          <Button onClick={() => onAnswer('reload')}>Reload</Button>
          <Button kind="danger" onClick={() => onAnswer('overwrite')}>
            Overwrite
          </Button>
        </div>
      </div>
    </Dialog>
  );
}
