// The dialogs of what is asked as edits are saved (see questions.ts).
import { useStore } from '@/shared/lib/store';
import { Button } from '@/shared/ui/button/buttons';
import { Dialog } from '@/shared/ui/overlay/overlays';
import { changedElsewhere, sharedBlock } from './questions';
import { SharedBlockDialog } from './SharedBlockDialog';

export function SaveQuestions({ project }: { project: string }) {
  const changed = useStore(changedElsewhere.asked);
  const shared = useStore(sharedBlock.asked);
  return (
    <>
      {changed && <ChangedDialog onAnswer={changed.answer} />}
      {shared && (
        <SharedBlockDialog project={project} block={shared.question} onAnswer={shared.answer} />
      )}
    </>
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
