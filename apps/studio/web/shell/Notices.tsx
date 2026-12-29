// Lines under the bar: what concerns every screen, that the server is
// gone (see api/events.ts), and that the project was made with an older
// GBKFIT, whose format this one updates: nothing is saved in it before;
// and what a screen says there (see ScreenHead).
import { useMemo, useState, type ReactNode } from 'react';
import type { Connection } from '../api/eventMessages';
import { useMigrateProject, useProject } from '../api/queries';
import { whenBriefly } from '../components/format';
import { ProblemSign, type Severity } from '../components/Problems';
import { Button, Named } from '../components/ui/basics';
import { Dialog } from '../components/ui/overlays';
import { Place } from '../components/ui/places';
import { useStudio } from '../studio';
import { projectName } from './ProjectMenu';

// What an action that writes in an older project says instead
export const UPDATE_FIRST = 'Update the project first';

// Whether the open project was made with an older GBKFIT
export function useOlder(): boolean {
  return useProject(useStudio().project).data?.older ?? false;
}

export function Notices({ connection }: { connection: Connection | null }) {
  const { project } = useStudio();
  const older = useOlder();
  const [updating, setUpdating] = useState(false);
  // (what the page shows, e.g. a run that runs, is of when it was lost)
  const since = useMemo(
    // oxlint-disable-next-line react/purity -- the time at which it was lost
    () => (connection === 'disconnected' ? whenBriefly(new Date().toISOString()) : null),
    [connection],
  );
  return (
    <div className="app-notices">
      {since !== null && (
        <Notice>
          No connection to the server since {since}: nothing can be saved or run until it is back
        </Notice>
      )}
      {connection === 'refused' && (
        <Notice>Not connected: open the link that the server printed as it started</Notice>
      )}
      {older && (
        <Notice severity="warning">
          Made with an older GBKFIT: update the project to change or run anything in it
          <Button kind="primary" onClick={() => setUpdating(true)}>
            Update…
          </Button>
        </Notice>
      )}
      <Place name="notices" />
      {updating && project !== null && (
        <UpdateDialog project={project} onClose={() => setUpdating(false)} />
      )}
    </div>
  );
}

export function Notice({
  severity = 'error',
  children,
}: {
  severity?: Severity;
  children: ReactNode;
}) {
  return (
    <div
      className="app-notice"
      data-severity={severity}
      role={severity === 'error' ? 'alert' : 'status'}
    >
      <ProblemSign severity={severity} />
      {children}
    </div>
  );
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
