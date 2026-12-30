// A project of an older GBKFIT has an older format. Nothing is saved in it until the user updates
// it.
import { usePageLocation } from '@/entities/location/pageLocation';
import { projectName } from '@/entities/project/projects';
import { useMigrateProject, useProject } from '@/entities/project/queries';
import { FormDialog } from '@/shared/ui/overlay/Dialog';
import { Named } from '@/shared/ui/text/Named';

// The text of an action that is disabled because the project is older
export const UPDATE_FIRST = 'Update the project first';

// Whether the open project has the format of an older GBKFIT
export function useOlder(): boolean {
  return useProject(usePageLocation().project).data?.is_older ?? false;
}

// Asks before it updates the format of a project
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
