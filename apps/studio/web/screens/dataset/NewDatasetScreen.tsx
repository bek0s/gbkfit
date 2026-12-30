import { useEffect, useState } from 'react';
import { newDraft } from '@/entities/dataset/draft';
import { datasetNameOf } from '@/entities/dataset/names';
import { go, useProjectPath } from '@/entities/location/place';
import { useCreateBlock } from '@/entities/piece/queries';
import { useProject } from '@/entities/project/queries';
import { HeadMenu } from '@/features/blocks/BlockMenu';
import { SaveButton, ScreenHead, UndoRedo } from '@/features/blocks/ScreenHead';
import { handOver } from '@/features/drafts/handedOver';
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

// A new dataset: its kind, its files and, once it has data, what is read from their
// header, and the edits of them. It is added once it has no error.
export function NewDatasetScreen() {
  const project = useProjectPath();
  const taken = useProject(project).data?.names.datasets ?? [];
  const isOlder = useOlder();
  const editor = useEditor(project, 'cube', newDraft('cube'));
  const create = useCreateBlock(project);
  const copying = useCopyConfig(editor.options);

  // Its name follows the file of the data until the user types one
  const [typed, setTyped] = useState('');
  const [isNamed, setNamed] = useState(false);
  const firstFile = editor.resolved.slots
    .map((slot) => editor.state.draft.items[slot.key].files.data?.file)
    .find((file) => file !== undefined);
  useEffect(() => {
    if (!isNamed) setTyped(firstFile ? freeName(datasetNameOf(firstFile), taken) : '');
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- the names taken change as this one is added
  }, [firstFile, isNamed]);
  const name = typed.trim();

  const block = { folder: 'datasets', name } as const;
  const commit = useCommit(project, editor, {
    write: async (content) => {
      await create.mutateAsync({ ...block, content });
      return true;
    },
    onSaved: (_, later) => {
      const edited = later();
      if (edited !== null) handOver({ project, block, edited });
      go({ kind: 'block', ...block }, true);
    },
  });
  const own = [...editor.problems, ...nameProblems(name, taken)];
  useUnsaved(firstFile !== undefined || isNamed);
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
              value={typed}
              placeholder="Name"
              aria-label="Name of the dataset"
              onChange={(event) => {
                setTyped(event.target.value);
                setNamed(true);
              }}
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
