// The start, with no project open: make one, or open one of those opened
// last (of those of the workspace, if none was); and which one the
// workspace does not have, if the address asked for it.
import { useState } from 'react';
import { projectName, RECENT } from '@/entities/project/projects';
import { withoutProject } from '@/entities/project/memory';
import { changeMemory, useMemory } from '@/entities/project/memoryStore';
import { openProject, usePlace } from '@/entities/project/place';
import { useProjects } from '@/entities/project/queries';
import { search } from '@/entities/project/search';
import { NewProjectDialog } from '@/features/projects/NewProjectDialog';
import { when } from '@/shared/lib/format';
import { Button } from '@/shared/ui/button/Button';
import { ItemRemoveButton } from '@/shared/ui/button/RemoveButton';
import { Failure } from '@/shared/ui/state/Note';
import { Named } from '@/shared/ui/text/Named';
import { ScreenFrame } from '@/shared/ui/view/ScreenFrame';

export function Welcome() {
  const { missing } = usePlace();
  const recent = useMemory().projects;
  const all = useProjects().data ?? [];
  const [making, setMaking] = useState(false);
  const listed: { path: string; at?: string }[] = (
    recent.length > 0 ? recent : all.map((path) => ({ path }))
  ).slice(0, RECENT);
  return (
    <ScreenFrame>
      <div className="welcome">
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
          <div className="welcome-projects">
            <h2>{recent.length > 0 ? 'Recent' : 'Projects'}</h2>
            {listed.map(({ path, at }) => (
              <div key={path} className="ui-line" data-removable>
                <button type="button" onClick={() => openProject(path)}>
                  <b>{projectName(path)}</b>
                  {at && <small>{when(at)}</small>}
                </button>
                {at && (
                  <ItemRemoveButton
                    label="Remove from Recent"
                    onClick={() => changeMemory((memory) => withoutProject(memory, path))}
                  />
                )}
              </div>
            ))}
            {all.length > listed.length && (
              <div className="ui-line">
                <button type="button" onClick={() => search('projects')}>
                  More…
                </button>
              </div>
            )}
          </div>
        )}
      </div>
      {making && <NewProjectDialog onClose={() => setMaking(false)} />}
    </ScreenFrame>
  );
}
