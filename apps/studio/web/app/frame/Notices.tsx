// Lines under the bar: what concerns every screen, that the server is
// gone (see stream.ts), and that the project was made with an older
// GBKFIT (see OlderProject); and what a screen says there (see
// ScreenHead).
import { useMemo, useState } from 'react';
import { usePageLocation } from '@/entities/location/pageLocation';
import { UpdateDialog, useOlder } from '@/features/projects/OlderProject';
import { whenBriefly } from '@/shared/lib/format';
import { Button } from '@/shared/ui/button/Button';
import { Slot } from '@/shared/ui/slots';
import { Notice } from '@/shared/ui/state/Notice';
import type { Connection } from '../snapshot';
import styles from './Notices.module.css';

export function Notices({ connection }: { connection: Connection | null }) {
  const { project } = usePageLocation();
  const older = useOlder();
  const [updating, setUpdating] = useState(false);
  // (what the page shows, e.g. a run that runs, is of when it was lost)
  const since = useMemo(
    // oxlint-disable-next-line react/purity -- the time at which it was lost
    () => (connection === 'disconnected' ? whenBriefly(new Date().toISOString()) : null),
    [connection],
  );
  return (
    <div className={styles.notices}>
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
      <Slot name="notices" />
      {updating && project !== null && (
        <UpdateDialog project={project} onClose={() => setUpdating(false)} />
      )}
    </div>
  );
}
