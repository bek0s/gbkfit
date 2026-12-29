import { useComparing } from '@/entities/comparison/comparison';
import { useDeleteRun } from '@/entities/run/queries';
import { NamedList } from '@/features/blocks/BlockMenu';
import type { AnyRun } from '@/shared/api/contract';
import { FormDialog } from '@/shared/ui/overlay/Dialog';
import { Named } from '@/shared/ui/text/Named';

// What deletes a run, once it is confirmed: the comparisons that compare it
// lose it
export function DeleteRunDialog({
  project,
  entry,
  onClose,
  onDeleted,
}: {
  project: string;
  entry: AnyRun;
  onClose: () => void;
  onDeleted: () => void;
}) {
  const remove = useDeleteRun();
  const comparing = useComparing(project, [entry.run]);
  return (
    <FormDialog
      title={
        <>
          Delete run {entry.number} of <Named>{entry.setup}</Named>?
        </>
      }
      action="Delete"
      kind="danger"
      disabled={remove.isPending}
      error={remove.error}
      onSubmit={() => remove.mutate(entry.run, { onSuccess: onDeleted })}
      onClose={onClose}
    >
      {comparing.length > 0 && (
        <p>
          Compared in <NamedList names={comparing} />
        </p>
      )}
    </FormDialog>
  );
}
