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
import { useDeleteProject, useProjects, useRenameProject } from '@/entities/project/queries';
import { search } from '@/entities/project/search';
import { NewProjectDialog } from '@/features/projects/NewProjectDialog';
import { workspace } from '@/shared/api/workspace';
import { Button } from '@/shared/ui/button/Button';
import { TextField } from '@/shared/ui/field/TextField';
import { Caret } from '@/shared/ui/icons/signs';
import { FormDialog } from '@/shared/ui/overlay/Dialog';
import { Menu } from '@/shared/ui/overlay/Menu';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Named } from '@/shared/ui/text/Named';
import styles from './ProjectMenu.module.css';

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
  if (project === null) return <span className={styles.none}>No project</span>;
  if (workspace().is_project) return <span className={styles.alone}>{projectName(project)}</span>;
  return (
    <>
      <Menu
        label="The projects"
        returnFocus={false}
        entries={entries}
        target={
          <Button kind="bare" className={styles.project} title="The projects">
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
    <FormDialog
      title="Rename project"
      action="Rename"
      disabled={!folder || folder === project || rename.isPending}
      error={rename.error}
      onSubmit={() =>
        rename.mutate(
          { path: project, to: folder },
          {
            onSuccess: (moved) => {
              onClose();
              projectMoved(project, moved.path);
            },
          },
        )
      }
      onClose={onClose}
    >
      <TextField value={path} label="Name" onChange={setPath} />
    </FormDialog>
  );
}

// Delete the open project and all its files, once its path is typed
function DeleteProjectDialog({ project, onClose }: { project: string; onClose: () => void }) {
  const remove = useDeleteProject();
  const [typed, setTyped] = useState('');
  return (
    <FormDialog
      title={
        <>
          Delete project <Named>{project}</Named>?
        </>
      }
      action="Delete"
      kind="danger"
      disabled={typed !== project || remove.isPending}
      error={remove.error}
      onSubmit={() =>
        remove.mutate(project, {
          onSuccess: () => {
            onClose();
            projectMoved(project, null);
          },
        })
      }
      onClose={onClose}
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
    </FormDialog>
  );
}
