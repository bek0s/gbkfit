// The project menu of the bar: the projects opened last, to switch to (each
// can be taken off the list), and the search of all those of the
// workspace; it makes a new project (see NewProjectDialog), and renames,
// deletes or closes the open one. The start (no project) lists the same
// projects. A workspace that is itself a project has no other: its name
// alone.
import { useState } from 'react';
import { projectName, RECENT } from '@/entities/project/projects';
import { withoutProject } from '@/entities/project/memory';
import { changeMemory, useMemory } from '@/entities/project/memoryStore';
import { openProject, projectMoved, usePlace } from '@/entities/project/place';
import { search } from '@/entities/project/search';
import { NewProjectDialog } from '@/features/projects/NewProjectDialog';
import { useDeleteProject, useProjects, useRenameProject } from '@/shared/api/queries';
import { workspace } from '@/shared/api/workspace';
import { Button } from '@/shared/ui/button/Button';
import { TextField } from '@/shared/ui/field/TextField';
import { Caret } from '@/shared/ui/icons/signs';
import { Dialog, DropMenu, type MenuEntry } from '@/shared/ui/overlay/overlays';
import { Named } from '@/shared/ui/text/Named';

export function ProjectMenu() {
  const { project } = usePlace();
  const recent = useMemory().projects;
  const all = useProjects().data ?? [];
  const [dialog, setDialog] = useState<'new' | 'rename' | 'delete' | null>(null);
  const listed = recent.slice(0, RECENT).map(({ path }) => path);
  const close = () => setDialog(null);
  const entries: MenuEntry[] = [
    ...(listed.length > 0 ? [{ section: 'Recent projects' }] : []),
    ...listed.map((path) =>
      path === project
        ? { label: projectName(path), onClick: () => openProject(path), current: true }
        : {
            label: projectName(path),
            onClick: () => openProject(path),
            onRemove: () => changeMemory((memory) => withoutProject(memory, path)),
            removeLabel: 'Remove from Recent',
          },
    ),
    ...(all.length > listed.length ? [{ label: 'More…', onClick: () => search('projects') }] : []),
    { line: true },
    { label: 'New project…', onClick: () => setDialog('new') },
    { line: true },
    { label: 'Rename project…', onClick: () => setDialog('rename') },
    { label: 'Delete project…', onClick: () => setDialog('delete') },
    { label: 'Close project', onClick: () => openProject(null) },
  ];
  if (project === null) return <span className="bar-none">No project</span>;
  if (workspace().is_project) return <span className="bar-alone">{projectName(project)}</span>;
  return (
    <>
      <DropMenu
        label="The projects"
        returnFocus={false}
        entries={entries}
        target={
          <Button kind="bare" className="bar-project" title="The projects">
            <span>{projectName(project)}</span>
            <Caret />
          </Button>
        }
      />
      {dialog === 'new' && <NewProjectDialog onClose={close} />}
      {dialog === 'rename' && <RenameProjectDialog project={project} onClose={close} />}
      {dialog === 'delete' && <DeleteProjectDialog project={project} onClose={close} />}
    </>
  );
}

// Move the open project to another folder of the workspace (its blocks
// name their files relative to it, so they follow)
function RenameProjectDialog({ project, onClose }: { project: string; onClose: () => void }) {
  const rename = useRenameProject();
  const [path, setPath] = useState(project);
  const folder = path.trim();
  return (
    <Dialog title="Rename project" onClose={onClose}>
      <form
        className="dialog-form"
        onSubmit={(event) => {
          event.preventDefault();
          if (!folder || folder === project) return;
          rename.mutate(
            { path: project, to: folder },
            {
              onSuccess: (moved) => {
                onClose();
                projectMoved(project, moved.path);
              },
            },
          );
        }}
      >
        <TextField value={path} label="Name" onChange={setPath} />
        {rename.error && <p className="error">{rename.error.message}</p>}
        <div className="dialog-actions">
          <Button onClick={onClose}>Cancel</Button>
          <Button
            kind="primary"
            type="submit"
            disabled={!folder || folder === project || rename.isPending}
          >
            Rename
          </Button>
        </div>
      </form>
    </Dialog>
  );
}

// Delete the open project and all its files, once its path is typed
function DeleteProjectDialog({ project, onClose }: { project: string; onClose: () => void }) {
  const remove = useDeleteProject();
  const [typed, setTyped] = useState('');
  return (
    <Dialog
      title={
        <>
          Delete project <Named>{project}</Named>?
        </>
      }
      onClose={onClose}
    >
      <form
        className="dialog-form"
        onSubmit={(event) => {
          event.preventDefault();
          if (typed !== project) return;
          remove.mutate(project, {
            onSuccess: () => {
              onClose();
              projectMoved(project, null);
            },
          });
        }}
      >
        <p>This cannot be undone.</p>
        <TextField
          value={typed}
          label={
            <>
              Type <Named>{project}</Named> to confirm
            </>
          }
          onChange={setTyped}
        />
        {remove.error && <p className="error">{remove.error.message}</p>}
        <div className="dialog-actions">
          <Button onClick={onClose}>Cancel</Button>
          <Button kind="danger" type="submit" disabled={typed !== project || remove.isPending}>
            Delete
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
