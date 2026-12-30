// The menu of the project in the bar. It lists the projects that were opened last, which can be
// taken off the list, and opens the search of all projects of the workspace. It makes a new project
// (see NewProjectDialog), and renames, deletes or closes the open one.
//
// While no project is open, the start lists the same projects. A workspace that is itself a project
// has no other, so the bar has only its name.
import { useState } from 'react';
import { projectName } from '@/entities/project/projects';
import { RECENT, withoutProject } from '@/entities/location/memory';
import { changeMemory, useMemory } from '@/entities/location/memoryStore';
import {
  leaveThen,
  openProject,
  projectDeleted,
  usePageLocation,
} from '@/entities/location/pageLocation';
import { useDeleteProject, useProjects } from '@/entities/project/queries';
import { search } from '@/entities/location/search';
import { useRenameProject } from '@/entities/renewal/renames';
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
  const { project } = usePageLocation();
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
    { label: 'Delete project…', onClick: () => leaveThen(() => setDialog('delete')) },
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

// Moves the open project to another folder of the workspace. Its pieces name their files relative
// to the project, so the files are still found.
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
      onSubmit={() => rename.mutate({ path: project, to: folder }, { onSuccess: onClose })}
      onClose={onClose}
    >
      <TextField value={path} label="Name" onChange={setPath} />
    </FormDialog>
  );
}

// Deletes the open project and all its files. The user has to type its path first.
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
            projectDeleted(project);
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
