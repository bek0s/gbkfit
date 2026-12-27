// What can be done to a block of the project, wherever it is shown (the
// head of its screen, its row in a table): rename it in place (Enter
// keeps the name typed, as does a click away; Escape lets it go; the
// blocks that name it follow), duplicate it, export it (the recipe of a
// fit, see ExportRecipe), or delete it (those that name it are shown
// first, as they will name nothing; of a fit, it asks whether its runs go
// too). The head of the screen of a block has its name, which a click
// renames, and its menu, of an icon at the end of the actions of the
// screen.
import { Tooltip } from '@mantine/core';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { useBlockPath, useCopyBlock, useDeleteBlock, useProject, useReferences, useRenameBlock, VALUED } from '../api/queries';
import { useComparing } from '../components/comparison';
import { MoreIcon } from '../components/icons';
import { Button } from '../components/ui/basics';
import { Dialog, DropMenu, type MenuEntry } from '../components/ui/overlays';
import { useStudio } from '../studio';
import { ExportRecipeDialog } from './ExportRecipe';
import { UPDATE_FIRST, useOlder } from './Notices';
import type { Saving } from './ScreenHead';
import { kindOf } from './sections';

// A block on its screen: whether it has edits, and what writes it as shown
type Draft = Pick<Saving, 'dirty' | 'save'>;

// The folders of the blocks that are duplicated
const DUPLICATED = ['galaxies', 'lenses', 'observations', 'datasets', 'setups'];

// The actions on a block: the entries of its menu, and what they do as the
// title of its button, whether it is being renamed (its place then shows a
// NameInput, or the title of BlockTitle), and the dialog that exports or
// deletes it, while it is open (or that says why it was not duplicated);
// draft: it as its screen has it, if on it: with edits, it is exported
// once they are saved, and without, as it is completed there
export function useBlockActions(project: string, folder: string, name: string, draft?: Draft) {
  const { go } = useStudio();
  const [renaming, setRenaming] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const path = useBlockPath(project, folder, name);
  const copy = useCopyBlock(project);
  const older = useOlder();
  const what = kindOf(folder).toLowerCase();
  const duplicated = DUPLICATED.includes(folder);
  const exported = folder === 'setups';
  // (the copy opens)
  const duplicate = () => copy.mutate(path, { onSuccess: (made) => go({ kind: 'block', ...made }) });
  const entries: MenuEntry[] = [
    { label: 'Rename', onClick: () => setRenaming(true) },
    ...(duplicated ? [{ label: 'Duplicate', onClick: duplicate }] : []),
    ...(exported ? [{ label: 'Export the recipe…', onClick: () => void (draft?.save() ?? Promise.resolve()).then(() => setExporting(true), () => undefined), ...(draft?.dirty ? { disabled: true, description: 'Save it first' } : {}) }] : []),
    { label: 'Delete…', onClick: () => setDeleting(true) },
  ].map((entry) => (older ? { ...entry, disabled: true, description: UPDATE_FIRST } : entry));
  const title = exported ? `Rename, duplicate, export or delete the ${what}` : duplicated ? `Rename, duplicate or delete the ${what}` : `Rename or delete the ${what}`;
  const dialog = deleting ? (
    <DeleteDialog project={project} folder={folder} name={name} path={path} onClose={() => setDeleting(false)} />
  ) : exporting ? (
    <ExportRecipeDialog path={path} onClose={() => setExporting(false)} />
  ) : copy.error ? (
    <Dialog title={`Duplicate the ${what}`} onClose={copy.reset}>
      <p className="error">{copy.error.message}</p>
    </Dialog>
  ) : null;
  return { path, entries, title, renaming, setRenaming, dialog };
}

export function useBlockHead(project: string, folder: string, name: string, draft?: Draft) {
  const { path, entries, title: does, renaming, setRenaming, dialog } = useBlockActions(project, folder, name, draft);
  const what = kindOf(folder).toLowerCase();
  const title = <BlockTitle key={name} project={project} folder={folder} name={name} path={path} renaming={renaming} onRenaming={setRenaming} />;
  const menu = (
    <>
      <DropMenu
        label={`The ${what}`}
        at="end"
        returnFocus={false}
        entries={entries}
        target={
          <Button title={does} aria-label={`The ${what}`} data-more>
            <MoreIcon />
          </Button>
        }
      />
      {dialog}
    </>
  );
  return { title, menu };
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
  const what = kindOf(folder).toLowerCase();
  if (renaming) return <TitleInput project={project} folder={folder} name={name} path={path} onDone={() => onRenaming(false)} />;
  return (
    <h1 className="block-title">
      <span className="block-title-box" title={`Rename the ${what}`} onClick={() => onRenaming(true)}>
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
    <Tooltip label={error} opened={error !== null} position="top-start" multiline maw={360} classNames={{ tooltip: 'problem-tip' }}>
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
  const what = kindOf(folder).toLowerCase();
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

// Blocks, by name and kind, under what a dialog says of them
export function BlockList({ blocks, children }: { blocks: { folder: string; name: string }[]; children: ReactNode }) {
  return (
    <div className="callout-list">
      <p>{children}</p>
      <ul>
        {blocks.map((block) => (
          <li key={`${block.folder}/${block.name}`}>
            <span className="mono">{block.name}</span> ({kindOf(block.folder).toLowerCase()})
          </li>
        ))}
      </ul>
    </div>
  );
}

function DeleteDialog({ project, folder, name, path, onClose }: DialogProps) {
  const { movedBlock } = useStudio();
  const remove = useDeleteBlock(project);
  const references = useReferences(path);
  // (not the comparisons of its fits, whose runs keep what they fitted)
  const named = (references.data ?? []).filter((block) => block.folder !== 'comparisons');
  const what = kindOf(folder).toLowerCase();
  // (of a fit: its runs, by their folders, which it asks about)
  const allRuns = useProject(project).data?.runs ?? [];
  const runs = folder === 'setups' ? allRuns.filter((run) => run.setup === name).map((run) => run.path) : [];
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
    <Dialog title={`Delete the ${what}`} onClose={onClose}>
      <div className="dialog-form">
        <p>
          This deletes the {what} <b className="mono">{name}</b>
          {VALUED.includes(folder) ? ', with the values of its parameters.' : '.'}
          {folder === 'datasets' && ' Its files of data stay in the project.'}
        </p>
        {named.length > 0 && (
          <BlockList blocks={named}>
            {named.length === 1 ? 'This block names it' : 'These blocks name it'}, and will name nothing once it is deleted, until changed:
          </BlockList>
        )}
        {runs.length > 0 && (
          <p>
            It has {runs.length === 1 ? 'a run' : `${runs.length} runs`}. Kept, {runs.length === 1 ? 'it stays' : 'they stay'} in{' '}
            <span className="mono">runs/{name}</span>, and a new fit of this name has {runs.length === 1 ? 'it' : 'them'} again.
          </p>
        )}
        {comparing.length > 0 && <BlockList blocks={comparing}>Deleted, its runs also leave:</BlockList>}
        {remove.error && <p className="error">{remove.error.message}</p>}
        <div className="dialog-actions">
          <Button onClick={onClose}>Cancel</Button>
          {runs.length > 0 && (
            <Button disabled={remove.isPending} onClick={() => deleteWith([])}>
              Delete, keep its runs
            </Button>
          )}
          <Button kind="danger" disabled={references.isPending || remove.isPending} onClick={() => deleteWith(runs)}>
            {runs.length > 0 ? 'Delete with its runs' : named.length > 0 ? 'Delete anyway' : 'Delete'}
          </Button>
        </div>
      </div>
    </Dialog>
  );
}
