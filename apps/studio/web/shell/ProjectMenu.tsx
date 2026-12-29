// The project menu of the bar: the projects opened last, to switch to (each
// can be taken off the list), and the search of all those of the
// workspace; it makes a new project, and renames, deletes or closes the
// open one. The start (no project) lists the same projects. A workspace
// that is itself a project has no other: its name alone.
import { useState } from 'react';
import { useCreateProject, useDeleteProject, useProjects, useRenameProject } from '../api/queries';
import { workspace } from '../api/workspace';
import { Button, Caret, Named, TextField } from '../components/ui/basics';
import { Dialog, DropMenu, type MenuEntry } from '../components/ui/overlays';
import { useStudio } from '../studio';

// How many of what was opened last a list shows (the search has them all)
export const RECENT = 5;

// The name of a project for people: its folder in the workspace, or that of
// the workspace, if it is itself the project ('.')
export function projectName(path: string): string {
  return path === '.' ? workspace().name : path;
}

export function ProjectMenu() {
  const { project, openProject, recent, forgetProject, search } = useStudio();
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
            onRemove: () => forgetProject(path),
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
          <button type="button" className="bar-button bar-project" title="The projects">
            <span>{projectName(project)}</span>
            <Caret />
          </button>
        }
      />
      {dialog === 'new' && <NewProjectDialog onClose={close} />}
      {dialog === 'rename' && <RenameProjectDialog project={project} onClose={close} />}
      {dialog === 'delete' && <DeleteProjectDialog project={project} onClose={close} />}
    </>
  );
}

// A new project: its folder in the workspace, made with the folders of its
// blocks; it opens once made
export function NewProjectDialog({ onClose }: { onClose: () => void }) {
  const { openProject } = useStudio();
  const create = useCreateProject();
  const [path, setPath] = useState('');
  const folder = path.trim();
  return (
    <Dialog title="New project" onClose={onClose}>
      <form
        className="dialog-form"
        onSubmit={(event) => {
          event.preventDefault();
          if (!folder) return;
          create.mutate(folder, {
            onSuccess: (made) => {
              onClose();
              openProject(made.path);
            },
          });
        }}
      >
        <TextField autoFocus mono value={path} placeholder="Name" label="Name" onChange={setPath} />
        {create.error && <p className="error">{create.error.message}</p>}
        <div className="dialog-actions">
          <Button onClick={onClose}>Cancel</Button>
          <Button kind="primary" submit disabled={!folder || create.isPending}>
            Create
          </Button>
        </div>
      </form>
    </Dialog>
  );
}

// Move the open project to another folder of the workspace (its blocks
// name their files relative to it, so they follow)
function RenameProjectDialog({ project, onClose }: { project: string; onClose: () => void }) {
  const { movedProject } = useStudio();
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
                movedProject(project, moved.path);
              },
            },
          );
        }}
      >
        <TextField autoFocus mono value={path} label="Name" onChange={setPath} />
        {rename.error && <p className="error">{rename.error.message}</p>}
        <div className="dialog-actions">
          <Button onClick={onClose}>Cancel</Button>
          <Button
            kind="primary"
            submit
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
  const { movedProject } = useStudio();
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
              movedProject(project, null);
            },
          });
        }}
      >
        <p>This cannot be undone.</p>
        <TextField
          autoFocus
          mono
          showLabel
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
          <Button kind="danger" submit disabled={typed !== project || remove.isPending}>
            Delete
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
