// A project made with an older GBKFIT, whose format this one updates:
// nothing is saved in it before.
import { usePlace } from '@/entities/project/place';
import { projectName } from '@/entities/project/projects';
import { useMigrateProject, useProject } from '@/shared/api/queries';
import { Button } from '@/shared/ui/button/Button';
import { Dialog } from '@/shared/ui/overlay/overlays';
import { Named } from '@/shared/ui/text/Named';

// What an action that writes in an older project says instead
export const UPDATE_FIRST = 'Update the project first';

// Whether the open project was made with an older GBKFIT
export function useOlder(): boolean {
  return useProject(usePlace().project).data?.older ?? false;
}

// What updates a project made with an older GBKFIT, once it is confirmed
export function UpdateDialog({ project, onClose }: { project: string; onClose: () => void }) {
  const update = useMigrateProject();
  return (
    <Dialog
      title={
        <>
          Update project <Named>{projectName(project)}</Named>?
        </>
      }
      onClose={onClose}
    >
      <div className="dialog-form">
        <p>
          A copy as it is now is kept beside it: <Named>{projectName(project)}_old</Named>
        </p>
        {update.error && <p className="error">{update.error.message}</p>}
        <div className="dialog-actions">
          <Button onClick={onClose}>Cancel</Button>
          <Button
            kind="primary"
            disabled={update.isPending}
            onClick={() => update.mutate(project, { onSuccess: onClose })}
          >
            {update.isPending ? 'Updating…' : 'Update'}
          </Button>
        </div>
      </div>
    </Dialog>
  );
}
