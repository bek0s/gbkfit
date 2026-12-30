// The start, while no project is open. It makes a project or opens one of those that were opened
// last, or, if there are none, one of the workspace. If the address asked for a project that the
// workspace does not have, it says so.
import { useState } from 'react';
import { projectName } from '@/entities/project/projects';
import { RECENT, withoutProject } from '@/entities/location/memory';
import { changeMemory, useMemory } from '@/entities/location/memoryStore';
import { openProject, usePageLocation } from '@/entities/location/pageLocation';
import { useProjects } from '@/entities/project/queries';
import { search } from '@/entities/location/search';
import { NewProjectDialog } from '@/features/projects/NewProjectDialog';
import { Button } from '@/shared/ui/button/Button';
import { Failure } from '@/shared/ui/state/Note';
import { Named } from '@/shared/ui/text/Named';
import { ScreenFrame } from '@/shared/ui/view/ScreenFrame';
import { RecentLine } from './RecentLine';
import styles from './Welcome.module.css';

export function Welcome() {
  const { missing } = usePageLocation();
  const recent = useMemory().projects;
  const all = useProjects().data ?? [];
  const [making, setMaking] = useState(false);
  const listed: { path: string; at?: string }[] = (
    recent.length > 0 ? recent : all.map((path) => ({ path }))
  ).slice(0, RECENT);
  return (
    <ScreenFrame>
      <div className={styles.welcome}>
        <h1>GBKFIT Studio</h1>
        {missing !== null && (
          <Failure>
            No project <Named>{projectName(missing)}</Named> in this workspace
          </Failure>
        )}
        <Button kind="primary" onClick={() => setMaking(true)}>
          New project…
        </Button>
        {listed.length > 0 && (
          <div className={styles.projects}>
            <h2>{recent.length > 0 ? 'Recent' : 'Projects'}</h2>
            {listed.map(({ path, at }) => (
              <RecentLine
                key={path}
                name={projectName(path)}
                at={at}
                onOpen={() => openProject(path)}
                onRemove={
                  at === undefined
                    ? undefined
                    : () => changeMemory((memory) => withoutProject(memory, path))
                }
              />
            ))}
            {all.length > listed.length && (
              <RecentLine name="More…" onOpen={() => search('projects')} />
            )}
          </div>
        )}
      </div>
      {making && <NewProjectDialog onClose={() => setMaking(false)} />}
    </ScreenFrame>
  );
}
