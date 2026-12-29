// What can be done to a block of the project, wherever it is shown (the
// head of its screen, its row in a table): rename it in place (Enter
// keeps the name typed, as does a click away; Escape lets it go; the
// blocks that name it follow), duplicate it, export it (the recipe of a
// fit, see ExportRecipeDialog), or delete it (those that name it are shown
// first, as they will name nothing; of a fit, it asks whether its runs go
// too). The head of the screen of a block has its name, which a click
// renames, and its menu, of an icon at the end of the actions of the
// screen.
import { Tooltip } from '@mantine/core';
import { Fragment, useEffect, useRef, useState } from 'react';
import { useComparing } from '@/entities/comparison/comparison';
import { countsText, kindOf } from '@/entities/project/sections';
import { useStudio } from '@/entities/project/studio';
import type { Saving } from '@/features/drafts/editing';
import { UPDATE_FIRST, useOlder } from '@/features/projects/OlderProject';
import {
  useBlockPath,
  useCopyBlock,
  useDeleteBlock,
  useProject,
  useReferences,
  useRenameBlock,
} from '@/shared/api/queries';
import { inSentence } from '@/shared/lib/format';
import { Button, Named } from '@/shared/ui/button/buttons';
import { MoreIcon } from '@/shared/ui/icons/icons';
import { Dialog, DialogList, DropMenu, type MenuEntry } from '@/shared/ui/overlay/overlays';
import { ExportRecipeDialog } from './ExportRecipeDialog';

// A block on its screen: whether it has edits, and what writes it as shown
type Draft = Pick<Saving, 'dirty' | 'save'>;

// The actions on a block: the entries of its menu, and what they do as the
// title of its button, whether it is being renamed (its place then shows a
// NameInput, or the title of BlockTitle), and the dialog that exports or
// deletes it, while it is open (or that says why it was not duplicated);
// draft: it as its screen has it, if on it: with edits, it is exported
// once they are saved, and without, as it is completed there; more: the
// entries of its screen, before what deletes it
export function useBlockActions(
  project: string,
  folder: string,
  name: string,
  draft?: Draft,
  more: MenuEntry[] = [],
) {
  const { go } = useStudio();
  const [renaming, setRenaming] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const path = useBlockPath(project, folder, name);
  const copy = useCopyBlock(project);
  const older = useOlder();
  const exported = folder === 'setups';
  // (the copy opens)
  const duplicate = () =>
    copy.mutate(path, { onSuccess: (made) => go({ kind: 'block', ...made }) });
  const entries: MenuEntry[] = [
    { label: 'Rename', onClick: () => setRenaming(true) },
    { label: 'Duplicate', onClick: duplicate },
    ...(exported
      ? [
          {
            label: 'Export recipe…',
            onClick: () =>
              void (draft?.save() ?? Promise.resolve()).then(
                () => setExporting(true),
                () => undefined,
              ),
            ...(draft?.dirty ? { disabled: true, description: 'Save it first' } : {}),
          },
        ]
      : []),
    ...more,
    { label: 'Delete…', onClick: () => setDeleting(true) },
  ].map((entry) => (older ? { ...entry, disabled: true, description: UPDATE_FIRST } : entry));
  const title = exported ? 'Rename, duplicate, export, delete' : 'Rename, duplicate, delete';
  const dialog = deleting ? (
    <DeleteDialog
      project={project}
      folder={folder}
      name={name}
      path={path}
      onClose={() => setDeleting(false)}
    />
  ) : exporting ? (
    <ExportRecipeDialog path={path} onClose={() => setExporting(false)} />
  ) : copy.error ? (
    <Dialog title="Not duplicated" onClose={copy.reset}>
      <p className="error">{copy.error.message}</p>
    </Dialog>
  ) : null;
  return { path, entries, title, renaming, setRenaming, dialog };
}

export function useBlockHead(
  project: string,
  folder: string,
  name: string,
  draft?: Draft,
  more?: MenuEntry[],
) {
  const {
    path,
    entries,
    title: does,
    renaming,
    setRenaming,
    dialog,
  } = useBlockActions(project, folder, name, draft, more);
  // (one just made opens with its name to be typed)
  const { unnamed, setUnnamed } = useStudio();
  const isUnnamed = unnamed?.folder === folder && unnamed.name === name;
  useEffect(() => {
    if (!isUnnamed) return;
    setRenaming(true);
    setUnnamed(null);
  }, [isUnnamed, setRenaming, setUnnamed]);
  const what = inSentence(kindOf(folder));
  const title = (
    <BlockTitle
      key={name}
      project={project}
      folder={folder}
      name={name}
      path={path}
      renaming={renaming}
      onRenaming={setRenaming}
    />
  );
  const menu = (
    <>
      <HeadMenu label={`The ${what}`} title={does} entries={entries} />
      {dialog}
    </>
  );
  return { title, menu };
}

// The menu at the end of the actions of a screen (title: what it does)
export function HeadMenu({
  label,
  title,
  entries,
}: {
  label: string;
  title: string;
  entries: MenuEntry[];
}) {
  return (
    <DropMenu
      label={label}
      at="end"
      returnFocus={false}
      entries={entries}
      target={
        <button type="button" className="bar-button bar-icon" title={title} aria-label={label}>
          <MoreIcon />
        </button>
      }
    />
  );
}

function BlockTitle({
  project,
  folder,
  name,
  path,
  renaming,
  onRenaming,
}: {
  project: string;
  folder: string;
  name: string;
  path: string;
  renaming: boolean;
  onRenaming: (renaming: boolean) => void;
}) {
  const what = inSentence(kindOf(folder));
  if (renaming)
    return (
      <TitleInput
        project={project}
        folder={folder}
        name={name}
        path={path}
        onDone={() => onRenaming(false)}
      />
    );
  return (
    <h1 className="block-title">
      <span
        role="presentation"
        className="block-title-box"
        title={`Rename the ${what}`}
        onClick={() => onRenaming(true)}
      >
        <span className="block-title-text">{name}</span>
      </span>
    </h1>
  );
}

interface RenameProps {
  project: string;
  folder: string;
  name: string;
  // The path of its file in the workspace
  path: string;
  onDone: () => void;
}

// (the name as it is renamed: an input over the name typed, which sizes
// its box as the name does, so that the box keeps its place and size)
function TitleInput(props: RenameProps) {
  const { typed, error, inputProps } = useRenaming(props);
  return (
    <h1 className="block-title" data-renaming>
      <span className="block-title-box">
        <span className="block-title-text">{typed || ' '}</span>
        <input className="block-title-input" size={1} {...inputProps} />
      </span>
      {error && <span className="block-title-error error">{error}</span>}
    </h1>
  );
}

// The name of a block as it is renamed in a row of a table: over the
// name, in its place (so that nothing moves), the error of the rename in a
// tooltip
export function NameInput(props: RenameProps) {
  const { error, inputProps } = useRenaming(props);
  return (
    <Tooltip
      label={error}
      opened={error !== null}
      position="top-start"
      multiline
      maw={360}
      classNames={{ tooltip: 'problem-tip' }}
    >
      <input className="name-input-row" data-error={error !== null || undefined} {...inputProps} />
    </Tooltip>
  );
}

// The state of a name being renamed: as typed, the error of the rename
// (if any), and the props of its input
function useRenaming({ project, folder, name, path, onDone }: RenameProps) {
  const { movedBlock } = useStudio();
  const rename = useRenameBlock(project);
  const [typed, setTyped] = useState(name);
  // (let go by Escape, or kept: not kept again by the blur that follows)
  const dropped = useRef(false);
  const input = useRef<HTMLInputElement>(null);
  const what = inSentence(kindOf(folder));
  // (a press anywhere else keeps the name, as a blur does: also where the
  // press does not take the focus, e.g. on a map)
  useEffect(() => {
    const onDown = (event: PointerEvent) => event.target !== input.current && input.current?.blur();
    document.addEventListener('pointerdown', onDown, true);
    return () => document.removeEventListener('pointerdown', onDown, true);
  }, []);
  const keep = () => {
    const next = typed.trim();
    if (dropped.current || rename.isPending) return;
    if (!next || next === name) {
      onDone();
      return;
    }
    rename.mutate(
      { path, folder, from: name, to: next },
      {
        onSuccess: () => {
          dropped.current = true;
          onDone();
          movedBlock(folder, name, next);
        },
      },
    );
  };
  const inputProps = {
    ref: input,
    autoFocus: true,
    spellCheck: false,
    'aria-label': `Name of the ${what}`,
    value: typed,
    onFocus: (event: React.FocusEvent<HTMLInputElement>) => event.target.select(),
    onChange: (event: React.ChangeEvent<HTMLInputElement>) => setTyped(event.target.value),
    onBlur: keep,
    onKeyDown: (event: React.KeyboardEvent<HTMLInputElement>) => {
      if (event.key === 'Enter') keep();
      if (event.key === 'Escape') {
        dropped.current = true;
        onDone();
      }
    },
  };
  return { typed, error: rename.error?.message ?? null, inputProps };
}

interface DialogProps {
  project: string;
  folder: string;
  name: string;
  // The path of its file in the workspace
  path: string;
  onClose: () => void;
}

// Names in a sentence, e.g. of the blocks that a dialog is about
export function NamedList({ names }: { names: string[] }) {
  return names.map((name, i) => (
    <Fragment key={name}>
      {i > 0 && ', '}
      <Named>{name}</Named>
    </Fragment>
  ));
}

function DeleteDialog({ project, folder, name, path, onClose }: DialogProps) {
  const { movedBlock } = useStudio();
  const remove = useDeleteBlock(project);
  const references = useReferences(path);
  // (not the comparisons of its fits, whose runs keep what they fitted)
  const named = (references.data ?? []).filter((block) => block.folder !== 'comparisons');
  const isMixed = named.some((block) => block.folder !== named[0].folder);
  const what = inSentence(kindOf(folder));
  // (of a fit: its runs, by their folders, which it asks about)
  const allRuns = useProject(project).data?.runs ?? [];
  const runs =
    folder === 'setups' ? allRuns.filter((run) => run.setup === name).map((run) => run.path) : [];
  const comparing = useComparing(project, runs);
  const deleteWith = (gone: string[]) =>
    remove.mutate(
      { path, runs: gone },
      {
        onSuccess: () => {
          onClose();
          movedBlock(folder, name, null);
        },
      },
    );
  return (
    <Dialog
      title={
        <>
          Delete {what} <Named>{name}</Named>?
        </>
      }
      onClose={onClose}
    >
      <div className="dialog-form">
        {named.length > 0 && (
          <>
            <p>Used by {countsText(named)}:</p>
            <DialogList
              label="What uses it"
              items={named.map((block) => ({
                key: `${block.folder}/${block.name}`,
                name: block.name,
                note: isMixed && inSentence(kindOf(block.folder)),
              }))}
            />
          </>
        )}
        {folder === 'datasets' && <p>Its data files stay in the project.</p>}
        {runs.length > 0 && <p>It has {runs.length === 1 ? 'a run' : `${runs.length} runs`}.</p>}
        {comparing.length > 0 && (
          <p>
            Its runs are compared in <NamedList names={comparing.map((block) => block.name)} />
          </p>
        )}
        {remove.error && <p className="error">{remove.error.message}</p>}
        <div className="dialog-actions">
          <Button onClick={onClose}>Cancel</Button>
          {runs.length > 0 && (
            <Button disabled={remove.isPending} onClick={() => deleteWith([])}>
              Delete, keep runs
            </Button>
          )}
          <Button
            kind="danger"
            disabled={references.isPending || remove.isPending}
            onClick={() => deleteWith(runs)}
          >
            {runs.length > 0 ? 'Delete with runs' : 'Delete'}
          </Button>
        </div>
      </div>
    </Dialog>
  );
}
