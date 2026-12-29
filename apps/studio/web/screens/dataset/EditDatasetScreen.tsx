import { useQueryClient } from '@tanstack/react-query';
import { useRef, useState } from 'react';
import { dataFilesChanged, useDeleteDataFile } from '@/entities/dataset/files';
import type { KindInfo } from '@/entities/dataset/kinds';
import { draftOfDataset, savedAgain } from '@/entities/dataset/options';
import { preparedFilesOf } from '@/entities/dataset/preparation';
import { BarTitle } from '@/features/blocks/BarTitle';
import { HeadMenu } from '@/features/blocks/BlockMenu';
import { SaveButton, ScreenHead, UndoRedo } from '@/features/blocks/ScreenHead';
import type { SharedAnswer } from '@/features/drafts/questions';
import { useSaveBlock } from '@/features/drafts/useSaveBlock';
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

// A dataset of the project that is edited, which is saved over it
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
  // How its files were prepared; null: they were not
  record: PreparationRecord | null;
  // Where its edit begins
  editing: Editing;
  onDone: () => void;
}) {
  const editor = useEditor(project, info.kind, editing.shown);
  // The draft of what is saved
  const [draft, setDraft] = useState(editing.saved);
  const saving = useSaveBlock(project, { folder: 'datasets', name }, saved, true);
  const remove = useDeleteDataFile();
  const client = useQueryClient();
  // Where it is to be saved, which is asked before its files are prepared
  const to = useRef<SharedAnswer>('all');
  const commit = useCommit(project, editor, {
    write: async (options, isPrepared) => {
      // With the options saved that a draft does not hold
      const content = savedAgain(info, saved.content, options, isPrepared);
      if (!(await saving.write({ content, values: null }, to.current))) return false;
      // The copies of the last preparation that it no longer reads go; the server keeps
      // any that the project still names
      const { items } = draftOfDataset(info, content, project);
      const read = Object.values(items).flatMap(({ files }) =>
        Object.values(files).map(({ file }) => file),
      );
      for (const file of record ? preparedFilesOf(record) : [])
        if (!read.includes(file)) await remove.mutateAsync(file).catch(() => undefined);
      void dataFilesChanged(client);
      return true;
    },
    onSaved: (written, shown) => (isSame(written, shown) ? onDone() : setDraft(written)),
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
  const problems = [...editor.problems, ...commit.problems];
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
