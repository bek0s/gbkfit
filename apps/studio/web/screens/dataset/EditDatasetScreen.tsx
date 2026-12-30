import { useRef, useState } from 'react';
import { useDeleteDataFile } from '@/entities/dataset/files';
import type { KindInfo } from '@/entities/dataset/kinds';
import { draftOfDataset, savedAgain } from '@/entities/dataset/options';
import { preparedFilesOf } from '@/entities/dataset/preparation';
import type { SharedAnswer } from '@/features/drafts/questions';
import { useSavePiece } from '@/features/drafts/useSavePiece';
import { BarTitle } from '@/features/pieces/BarTitle';
import { HeadMenu } from '@/features/pieces/PieceMenu';
import { SaveButton, ScreenHead, UndoRedo } from '@/features/pieces/ScreenHead';
import type { Piece, PreparationRecord } from '@/shared/api/contract';
import { hasError } from '@/shared/lib/problems';
import { isSame } from '@/shared/lib/same';
import { useUnsaved } from '@/shared/lib/unsaved';
import { Button } from '@/shared/ui/button/Button';
import { useCopyConfig } from './copyConfig';
import { DatasetFrame } from './DatasetFrame';
import { DatasetEditor } from './editor/DatasetEditor';
import type { Editing } from './editor/editing';
import { useCommit } from './editor/useCommit';
import { useEditor } from './editor/useEditor';

// The screen on which a dataset of the project is edited. Save replaces the saved dataset, or makes
// a new one if other pieces use the dataset and the user wants to leave them as they are.
export function EditDatasetScreen({
  project,
  name,
  info,
  saved,
  record,
  editing,
  onDone,
}: {
  project: string;
  name: string;
  info: KindInfo;
  saved: Piece;
  // The record of the preparation of the files; null if they were not prepared
  record: PreparationRecord | null;
  // The drafts that the editor starts with
  editing: Editing;
  onDone: () => void;
}) {
  const editor = useEditor(project, info.kind, editing.shown);
  // The draft of the saved dataset
  const [draft, setDraft] = useState(editing.saved);
  const saving = useSavePiece(project, { folder: 'datasets', name }, saved, true);
  const remove = useDeleteDataFile();
  // Whether the dataset is saved for all its users or as a new piece. The question is asked before
  // the files are prepared.
  const to = useRef<SharedAnswer>('all');
  const commit = useCommit(project, editor, {
    write: async (options, isPrepared, later) => {
      // A draft does not contain all options of a dataset. The others stay as they are saved.
      const content = savedAgain(info, saved.content, options, isPrepared);
      if (!(await saving.write({ has: { content, values: null }, to: to.current, later })))
        return false;
      // Delete the copies of the last preparation that the dataset no longer uses. The server
      // refuses to delete a file that another piece of the project uses.
      const { items } = draftOfDataset(info, content, project);
      const read = Object.values(items).flatMap(({ files }) =>
        Object.values(files).map(({ file }) => file),
      );
      for (const file of record ? preparedFilesOf(record) : [])
        if (!read.includes(file)) await remove.mutateAsync(file).catch(() => undefined);
      return true;
    },
    onSaved: (written, later) => (later() === null ? onDone() : setDraft(written)),
  });
  const save = async () => {
    const answer = await saving.ask();
    if (answer === null) return;
    to.current = answer;
    commit.commit();
  };
  const isEdited = !isSame(editor.state.draft, draft);
  useUnsaved(isEdited);
  const copying = useCopyConfig(savedAgain(info, saved.content, editor.options, false));
  const problems = [...editor.problems, ...editor.preview.problems, ...commit.problems];
  return (
    <DatasetFrame problems={problems}>
      <ScreenHead
        title={<BarTitle>{name}</BarTitle>}
        dirty={isEdited}
        menu={<HeadMenu label="The dataset" title="Copy its config" entries={copying.entries} />}
      >
        <UndoRedo {...editor.state} />
        <Button kind="bare" title="Leaves it as it was" onClick={onDone}>
          Cancel
        </Button>
        <SaveButton
          disabled={hasError(editor.problems) || editor.isReading || !isEdited}
          saving={commit.isBusy}
          title={commit.phase ?? undefined}
          onClick={() => void save()}
        />
      </ScreenHead>
      {copying.said}
      <DatasetEditor project={project} editor={editor} />
    </DatasetFrame>
  );
}
