// The start, with no project open: make one, open one of the workspace,
// or one of those opened last; and which one the workspace does not have,
// if the address asked for it.
import { Button, NavItem } from '../components/ui/basics';
import { useState } from 'react';
import { ProjectDialogs, projectName } from '../shell/ProjectMenu';
import { useStudio } from '../studio';

export function Welcome() {
  const { openProject, missing, recent } = useStudio();
  const [dialog, setDialog] = useState<'new' | 'open' | null>(null);
  return (
    <section className="screen">
      <div className="welcome">
        <h1>GBKFIT Studio</h1>
        <p>Everything lives in a project: a folder of the workspace with its data, its galaxies and its fits.</p>
        {missing !== null && (
          <p className="error">
            No project <b>{projectName(missing)}</b> in this workspace.
          </p>
        )}
        <div className="welcome-actions">
          <Button kind="primary" onClick={() => setDialog('new')}>
            New project…
          </Button>
          <Button onClick={() => setDialog('open')}>Open a project…</Button>
        </div>
        {recent.length > 0 && (
          <div className="recent">
            <div className="eyebrow">Recent</div>
            {recent.map((path) => (
              <NavItem key={path} mono label={projectName(path)} onClick={() => openProject(path)} />
            ))}
          </div>
        )}
      </div>
      <ProjectDialogs dialog={dialog} onClose={() => setDialog(null)} />
    </section>
  );
}
