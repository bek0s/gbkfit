// The actions on a piece, in the head of its screen and in its row of a table: rename, duplicate,
// export and delete.
//
// Rename happens in place. Enter or a click elsewhere keeps the new name, and Escape drops it. The
// pieces that use this piece get the new name.
// Export is for the recipe of a fit (see ExportRecipeDialog).
// Delete lists the pieces that use this piece first. For a fit, it asks whether to delete the runs
// too.
import { useQueryClient } from '@tanstack/react-query';
import { Fragment, useEffect, useRef, useState } from 'react';
import { useComparing } from '@/entities/comparison/comparison';
import { useCopyPiece, useDeletePiece, useRenamePiece } from '@/entities/piece/queries';
import {
  PIECE_KINDS,
  pieceCountsText,
  kindOfFolder,
  type ScreenFolder,
} from '@/entities/project/pieceKinds';
import { pieceMoved, go, usePageLocation } from '@/entities/location/pageLocation';
import { useReferences } from '@/entities/project/queries';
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
import titleStyles from './PieceTitle.module.css';
import { ExportRecipeDialog } from './ExportRecipeDialog';
import styles from './NameInput.module.css';

// What the screen of a piece adds to its menu.
//
// draft: The state of its edits, and the function that saves them.
// more: More entries of the menu.
interface OnScreen {
  draft?: Pick<Saving, 'dirty' | 'save'>;
  more?: MenuEntry[];
}

// The menu of a piece and the state of its actions.
//
// Return the entries of the menu, whether the piece is being renamed, and the open dialog, if any.
// While the piece is renamed, the caller shows a field in the place of its name.
//
// draft: The draft on the screen of the piece. An export saves it first.
// more: Entries before Delete.
// isNew: Whether the piece was just made. It is then renamed from the start.
export function usePieceActions(
  project: string,
  folder: ScreenFolder,
  name: string,
  { draft, more = [], isNew = false }: OnScreen & { isNew?: boolean } = {},
) {
  const [renaming, setRenaming] = useState(isNew);
  const [exporting, setExporting] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const copy = useCopyPiece(project);
  const older = useOlder();
  const exported = folder === 'setups';
  // The copy opens.
  const duplicate = () =>
    copy.mutate(
      { folder, name },
      { onSuccess: ({ name: made }) => go({ kind: 'piece', folder, name: made }) },
    );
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
      onClose={() => setDeleting(false)}
    />
  ) : exporting ? (
    <ExportRecipeDialog project={project} setup={name} onClose={() => setExporting(false)} />
  ) : copy.error ? (
    <Dialog title="Not duplicated" onClose={copy.reset}>
      <Failure>{copy.error.message}</Failure>
    </Dialog>
  ) : null;
  return { entries, title, renaming, setRenaming, dialog };
}

export function usePieceHead(
  project: string,
  folder: ScreenFolder,
  name: string,
  onScreen?: OnScreen,
) {
  const {
    entries,
    title: does,
    renaming,
    setRenaming,
    dialog,
  } = usePieceActions(project, folder, name, { ...onScreen, isNew: usePageLocation().isNew });
  const what = inSentence(PIECE_KINDS[folder].one);
  const title = (
    <PieceTitle
      key={name}
      project={project}
      folder={folder}
      name={name}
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

// The menu at the right end of the head of a screen.
//
// title: The actions in the menu, for the tooltip.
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

function PieceTitle({
  project,
  folder,
  name,
  renaming,
  onRenaming,
}: {
  project: string;
  folder: ScreenFolder;
  name: string;
  renaming: boolean;
  onRenaming: (renaming: boolean) => void;
}) {
  const what = inSentence(PIECE_KINDS[folder].one);
  if (renaming)
    return (
      <TitleInput project={project} folder={folder} name={name} onDone={() => onRenaming(false)} />
    );
  return (
    <h1 className={titleStyles.title}>
      <span
        role="presentation"
        className={titleStyles.box}
        title={`Rename the ${what}`}
        onClick={() => onRenaming(true)}
      >
        <span className={titleStyles.text}>{name}</span>
      </span>
    </h1>
  );
}

interface RenameProps {
  project: string;
  folder: ScreenFolder;
  name: string;
  onDone: () => void;
}

// The field that renames a piece in the head of its screen. The typed name is also laid out as
// hidden text under the input, so that the input has the width of the name and nothing moves.
function TitleInput(props: RenameProps) {
  const { typed, error, inputProps } = useRenaming(props);
  return (
    <h1 className={titleStyles.title} data-renaming>
      <span className={titleStyles.box}>
        <span className={titleStyles.text}>{typed || ' '}</span>
        <input className={titleStyles.input} size={1} {...inputProps} />
      </span>
      {error && (
        <Failure inline className={titleStyles.error}>
          {error}
        </Failure>
      )}
    </h1>
  );
}

// The field that renames a piece in a row of a table. It lies over the name, so that nothing moves.
// An error is shown in a tooltip.
export function PieceNameInput(props: RenameProps) {
  const { error, inputProps } = useRenaming(props);
  return (
    <ProblemTip text={error} opened={error !== null}>
      <input className={styles.input} data-error={error !== null || undefined} {...inputProps} />
    </ProblemTip>
  );
}

// The state of a rename: the typed name, the error, and the props of the input
function useRenaming({ project, folder, name, onDone }: RenameProps) {
  const client = useQueryClient();
  const rename = useRenamePiece(project);
  const [typed, setTyped] = useState(name);
  // Whether the rename is finished, by Escape or by a save. The blur event that follows must not
  // save it again.
  const dropped = useRef(false);
  const input = useRef<HTMLInputElement>(null);
  const what = inSentence(PIECE_KINDS[folder].one);
  // A press elsewhere keeps the name, also a press that does not move the focus, e.g. on a map.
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
      { folder, name, to: next },
      {
        onSuccess: () => {
          dropped.current = true;
          onDone();
          if (folder === 'setups') fitMoved(client, project, name, next);
          pieceMoved(project, { folder, name }, next);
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
  folder: ScreenFolder;
  name: string;
  onClose: () => void;
}

// Several names in a sentence, e.g. in a dialog
export function NamedList({ names }: { names: string[] }) {
  return names.map((name, i) => (
    <Fragment key={name}>
      {i > 0 && ', '}
      <Named>{name}</Named>
    </Fragment>
  ));
}

function DeleteDialog({ project, folder, name, onClose }: DialogProps) {
  const client = useQueryClient();
  const remove = useDeletePiece(project);
  const references = useReferences(project, folder, name);
  // The comparisons of the runs of a fit are named apart: they still show the runs after the fit is
  // deleted.
  const named = (references ?? []).filter((piece) => piece.folder !== 'comparisons');
  const isMixed = named.some((piece) => piece.folder !== named[0].folder);
  const what = inSentence(PIECE_KINDS[folder].one);
  // The runs of a fit. The dialog asks whether to delete them too.
  const isFit = folder === 'setups';
  const ofFit = useRunsOf(project, name);
  const runs = isFit ? (ofFit ?? []).map(({ id }) => id) : [];
  const comparing = useComparing(project, runs);
  const deleteIt = (withRuns: boolean) =>
    remove.mutate(
      { folder, name, withRuns },
      {
        onSuccess: () => {
          onClose();
          if (withRuns) fitMoved(client, project, name, null);
          pieceMoved(project, { folder, name }, null);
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
      disabled={references === undefined || (isFit && ofFit === undefined) || remove.isPending}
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
          <p>Used by {pieceCountsText(named)}:</p>
          <DialogList
            label="What uses it"
            items={named.map((piece) => ({
              key: `${piece.folder}/${piece.name}`,
              name: piece.name,
              note: isMixed && inSentence(kindOfFolder(piece.folder).one),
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
