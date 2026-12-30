// A project made with an older GBKFIT, whose format this one updates:
// nothing is saved in it before.
import { usePageLocation } from '@/entities/location/pageLocation';
import { projectName } from '@/entities/project/projects';
import { useMigrateProject, useProject } from '@/entities/project/queries';
import { FormDialog } from '@/shared/ui/overlay/Dialog';
import { Named } from '@/shared/ui/text/Named';

// What an action that writes in an older project says instead
export const UPDATE_FIRST = 'Update the project first';

// Whether the open project was made with an older GBKFIT
export function useOlder(): boolean {
  return useProject(usePageLocation().project).data?.is_older ?? false;
}

// What updates a project made with an older GBKFIT, once it is confirmed
export function UpdateDialog({ project, onClose }: { project: string; onClose: () => void }) {
  const update = useMigrateProject();
  return (
    <FormDialog
      title={
        <>
          Update project <Named>{projectName(project)}</Named>?
        </>
      }
      action={update.isPending ? 'Updating…' : 'Update'}
      disabled={update.isPending}
      error={update.error}
      onSubmit={() => update.mutate(project, { onSuccess: onClose })}
      onClose={onClose}
    >
      <p>
        A copy as it is now is kept beside it: <Named>{projectName(project)}_old</Named>
      </p>
    </FormDialog>
  );
}
