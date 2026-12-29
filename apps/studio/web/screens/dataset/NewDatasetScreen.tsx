import { useEffect, useState } from 'react';
import { newDraft } from '@/entities/dataset/draft';
import { suggestName } from '@/entities/dataset/names';
import { useCreateBlock } from '@/entities/piece/queries';
import { go, useProjectPath } from '@/entities/project/place';
import { useProject } from '@/entities/project/queries';
import { HeadMenu } from '@/features/blocks/BlockMenu';
import { SaveButton, ScreenHead, UndoRedo } from '@/features/blocks/ScreenHead';
import { UpdateDialog, useOlder } from '@/features/projects/OlderProject';
import { hasError, type Problem } from '@/shared/lib/problems';
import { isSame } from '@/shared/lib/same';
import { forgetUnsaved, useUnsaved } from '@/shared/lib/unsaved';
import { Button } from '@/shared/ui/button/Button';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useCopyConfig } from './copyConfig';
import { DatasetFrame } from './DatasetFrame';
import { DatasetEditor } from './editor/DatasetEditor';
import { handOver } from './editor/editing';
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
    if (!isNamed) setTyped(firstFile ? suggestName(firstFile, taken) : '');
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- the names taken change as this one is added
  }, [firstFile, isNamed]);
  const name = typed.trim();

  const commit = useCommit(project, editor, {
    write: async (content) => {
      await create.mutateAsync({ folder: 'datasets', name, content });
      return true;
    },
    onSaved: (saved, shown) => {
      if (!isSame(saved, shown)) handOver({ project, name, editing: { saved, shown } });
      forgetUnsaved();
      go({ kind: 'block', folder: 'datasets', name });
    },
  });
  const own = [...editor.problems, ...nameProblems(name, taken)];
  useUnsaved(firstFile !== undefined || isNamed);
  const leave = () => go({ kind: 'section', key: 'data' });
  if (isOlder) return <UpdateDialog project={project} onClose={leave} />;
  return (
    <DatasetFrame problems={[...own, ...commit.problems]}>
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
