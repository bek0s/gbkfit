// What can be done to a block of the project, wherever it is shown (the
// head of its screen, its row in a table): rename it in place (Enter
// keeps the name typed, as does a click away; Escape lets it go; the
// blocks that name it follow), duplicate it, export it (the recipe of a
// fit, see ExportRecipeDialog), or delete it (those that name it are shown
// first, as they will name nothing; of a fit, it asks whether its runs go
// too). The head of the screen of a block has its name, which a click
// renames, and its menu, of an icon at the end of the actions of the
// screen.
import { useQueryClient } from '@tanstack/react-query';
import { Fragment, useEffect, useRef, useState } from 'react';
import { useComparing } from '@/entities/comparison/comparison';
import {
  useCopyBlock,
  useDeleteBlock,
  useReferences,
  useRenameBlock,
} from '@/entities/piece/queries';
import { BLOCK_KINDS, countsText, kindOf, type BlockFolder } from '@/entities/project/blockKinds';
import { blockMoved, go, usePlace } from '@/entities/project/place';
import { useBlockPath } from '@/entities/project/queries';
import { fitMoved, useRunsOf } from '@/entities/run/queries';
import type { Saving } from '@/features/drafts/useSaving';
import { UPDATE_FIRST, useOlder } from '@/features/projects/OlderProject';
import { inSentence } from '@/shared/lib/format';
import { Button } from '@/shared/ui/button/Button';
import { IconButton } from '@/shared/ui/button/IconButton';
import { MoreIcon } from '@/shared/ui/icons/icons';
import { Dialog, FormDialog } from '@/shared/ui/overlay/Dialog';
import { DialogList } from '@/shared/ui/overlay/DialogList';
import { Menu } from '@/shared/ui/overlay/Menu';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Failure } from '@/shared/ui/state/Note';
import { ProblemTip } from '@/shared/ui/state/ProblemTip';
import { Named } from '@/shared/ui/text/Named';
import { ExportRecipeDialog } from './ExportRecipeDialog';
import styles from './NameInput.module.css';

// A block on its screen: whether it has edits, and what writes it as shown;
// and the other entries of its menu there
interface OnScreen {
  draft?: Pick<Saving, 'dirty' | 'save'>;
  more?: MenuEntry[];
}

// The actions on a block: the entries of its menu, and what they do as the
// title of its button, whether it is being renamed (its place then shows a
// NameInput, or the title of BlockTitle), and the dialog that exports or
// deletes it, while it is open (or that says why it was not duplicated);
// draft: it as its screen has it, if on it: with edits, it is exported
// once they are saved, and without, as it is completed there; more: before
// what deletes it; isNew: just made, it is being named from the start
export function useBlockActions(
  project: string,
  folder: BlockFolder,
  name: string,
  { draft, more = [], isNew = false }: OnScreen & { isNew?: boolean } = {},
) {
  const [renaming, setRenaming] = useState(isNew);
  const [exporting, setExporting] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const path = useBlockPath(project, folder, name);
  const copy = useCopyBlock(project);
  const older = useOlder();
  const exported = folder === 'setups';
  // (the copy opens)
  const duplicate = () =>
    copy.mutate(path, { onSuccess: ({ name: made }) => go({ kind: 'block', folder, name: made }) });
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
    <ExportRecipeDialog project={project} setup={name} onClose={() => setExporting(false)} />
  ) : copy.error ? (
    <Dialog title="Not duplicated" onClose={copy.reset}>
      <Failure>{copy.error.message}</Failure>
    </Dialog>
  ) : null;
  return { path, entries, title, renaming, setRenaming, dialog };
}

export function useBlockHead(
  project: string,
  folder: BlockFolder,
  name: string,
  onScreen?: OnScreen,
) {
  const {
    path,
    entries,
    title: does,
    renaming,
    setRenaming,
    dialog,
  } = useBlockActions(project, folder, name, { ...onScreen, isNew: usePlace().isNew });
  const what = inSentence(BLOCK_KINDS[folder].one);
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
    <Menu
      label={label}
      side="end"
      returnFocus={false}
      entries={entries}
      target={
        <IconButton title={title} label={label}>
          <MoreIcon />
        </IconButton>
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
  folder: BlockFolder;
  name: string;
  path: string;
  renaming: boolean;
  onRenaming: (renaming: boolean) => void;
}) {
  const what = inSentence(BLOCK_KINDS[folder].one);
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
  folder: BlockFolder;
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
      {error && (
        <Failure inline className="block-title-error">
          {error}
        </Failure>
      )}
    </h1>
  );
}

// The name of a block as it is renamed in a row of a table: over the
// name, in its place (so that nothing moves), the error of the rename in a
// tooltip
export function NameInput(props: RenameProps) {
  const { error, inputProps } = useRenaming(props);
  return (
    <ProblemTip text={error} opened={error !== null}>
      <input className={styles.input} data-error={error !== null || undefined} {...inputProps} />
    </ProblemTip>
  );
}

// The state of a name being renamed: as typed, the error of the rename
// (if any), and the props of its input
function useRenaming({ project, folder, name, path, onDone }: RenameProps) {
  const client = useQueryClient();
  const rename = useRenameBlock(project);
  const [typed, setTyped] = useState(name);
  // (let go by Escape, or kept: not kept again by the blur that follows)
  const dropped = useRef(false);
  const input = useRef<HTMLInputElement>(null);
  const what = inSentence(BLOCK_KINDS[folder].one);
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
          if (folder === 'setups') fitMoved(client, project, name, next);
          blockMoved({ folder, name }, next);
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
  folder: BlockFolder;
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
  const client = useQueryClient();
  const remove = useDeleteBlock(project);
  const references = useReferences(path);
  // (not the comparisons of its fits, whose runs keep what they fitted)
  const named = (references.data ?? []).filter((block) => block.folder !== 'comparisons');
  const isMixed = named.some((block) => block.folder !== named[0].folder);
  const what = inSentence(BLOCK_KINDS[folder].one);
  // (of a fit: its runs, by their folders, which it asks about)
  const isFit = folder === 'setups';
  const ofFit = useRunsOf(project, name);
  const runs = isFit ? (ofFit ?? []).map(({ run }) => run) : [];
  const comparing = useComparing(project, runs);
  const deleteIt = (withRuns: boolean) =>
    remove.mutate(
      { path, runs: withRuns },
      {
        onSuccess: () => {
          onClose();
          if (withRuns) fitMoved(client, project, name, null);
          blockMoved({ folder, name }, null);
        },
      },
    );
  return (
    <FormDialog
      title={
        <>
          Delete {what} <Named>{name}</Named>?
        </>
      }
      action={runs.length > 0 ? 'Delete with runs' : 'Delete'}
      kind="danger"
      disabled={references.isPending || (isFit && ofFit === undefined) || remove.isPending}
      error={remove.error}
      others={
        runs.length > 0 && (
          <Button disabled={remove.isPending} onClick={() => deleteIt(false)}>
            Delete, keep runs
          </Button>
        )
      }
      onSubmit={() => deleteIt(runs.length > 0)}
      onClose={onClose}
    >
      {named.length > 0 && (
        <>
          <p>Used by {countsText(named)}:</p>
          <DialogList
            label="What uses it"
            items={named.map((block) => ({
              key: `${block.folder}/${block.name}`,
              name: block.name,
              note: isMixed && inSentence(kindOf(block.folder).one),
            }))}
          />
        </>
      )}
      {folder === 'datasets' && <p>Its data files stay in the project.</p>}
      {runs.length > 0 && <p>It has {runs.length === 1 ? 'a run' : `${runs.length} runs`}.</p>}
      {comparing.length > 0 && (
        <p>
          Its runs are compared in <NamedList names={comparing} />
        </p>
      )}
    </FormDialog>
  );
}
