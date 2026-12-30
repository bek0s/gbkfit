import { useMemo, useState } from 'react';
import { newDraft } from '@/entities/dataset/draft';
import { datasetNameOf } from '@/entities/dataset/names';
import { go, useProjectPath } from '@/entities/location/pageLocation';
import { useCreatePiece } from '@/entities/piece/queries';
import { useProject } from '@/entities/project/queries';
import { handOver } from '@/features/drafts/handedOver';
import { HeadMenu } from '@/features/pieces/PieceMenu';
import { SaveButton, ScreenHead, UndoRedo } from '@/features/pieces/ScreenHead';
import { UpdateDialog, useOlder } from '@/features/projects/OlderProject';
import { freeName } from '@/shared/lib/freeName';
import { hasError, type Problem } from '@/shared/lib/problems';
import { useUnsaved } from '@/shared/lib/unsaved';
import { Button } from '@/shared/ui/button/Button';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useCopyConfig } from './copyConfig';
import { DatasetFrame } from './DatasetFrame';
import { DatasetEditor } from './editor/DatasetEditor';
import { useCommit } from './editor/useCommit';
import { useEditor } from './editor/useEditor';
import styles from './NewDatasetScreen.module.css';

// The screen of a new dataset. The user chooses the kind and the files. Once there are data, the
// sheet also has the properties from the headers and the edits. The dataset can be saved when it
// has no error.
export function NewDatasetScreen() {
  const project = useProjectPath();
  const taken = useProject(project).data?.names.datasets ?? [];
  const isOlder = useOlder();
  const editor = useEditor(project, 'cube', newDraft('cube'));
  const create = useCreatePiece(project);
  const copying = useCopyConfig(editor.options);

  // The name comes from the first data file until the user types a name
  const [typed, setTyped] = useState<string | null>(null);
  const firstFile = editor.resolved.slots
    .map((slot) => editor.state.draft.items[slot.key].files.data?.file)
    .find((file) => file !== undefined);
  const nameOfFile = useMemo(
    () => (firstFile === undefined ? '' : freeName(datasetNameOf(firstFile), taken)),
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- `taken` has this name after the save
    [firstFile],
  );
  const shownName = typed ?? nameOfFile;
  const name = shownName.trim();

  const piece = { folder: 'datasets', name } as const;
  const commit = useCommit(project, editor, {
    write: async (content) => {
      await create.mutateAsync({ ...piece, content });
      return true;
    },
    onSaved: (_, later) => {
      const edited = later();
      if (edited !== null) handOver({ project, piece, edited });
      go({ kind: 'piece', ...piece }, true);
    },
  });
  const own = [...editor.problems, ...nameProblems(name, taken)];
  useUnsaved(firstFile !== undefined || typed !== null);
  const leave = () => go({ kind: 'section', key: 'data' });
  if (isOlder) return <UpdateDialog project={project} onClose={leave} />;
  return (
    <DatasetFrame problems={[...own, ...editor.preview.problems, ...commit.problems]}>
      <ScreenHead
        menu={<HeadMenu label="The dataset" title="Copy its config" entries={copying.entries} />}
        title={
          <ProblemField path={['name']} label="Name" className={styles.field}>
            <input
              className={styles.name}
              value={shownName}
              placeholder="Name"
              aria-label="Name of the dataset"
              onChange={(event) => setTyped(event.target.value)}
            />
          </ProblemField>
        }
      >
        <UndoRedo {...editor.state} />
        <Button kind="bare" title="Leaves without making it" onClick={leave}>
          Discard
        </Button>
        <SaveButton
          disabled={hasError(own) || editor.isReading}
          saving={commit.isBusy}
          title={commit.phase ?? undefined}
          onClick={commit.commit}
        />
      </ScreenHead>
      {copying.said}
      <DatasetEditor project={project} editor={editor} isNew />
    </DatasetFrame>
  );
}

function nameProblems(name: string, taken: string[]): Problem[] {
  const message = name === '' ? 'missing' : taken.includes(name) ? `'${name}' taken` : null;
  return message === null ? [] : [{ severity: 'error', path: ['name'], message }];
}
