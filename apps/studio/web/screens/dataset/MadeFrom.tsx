// The section of the sheet that says how a dataset was made. The dataset uses original files, or
// copies that a preparation wrote. For copies, the section shows the time of the preparation, the
// original files and the edits, from the record that the server has kept.
//
// The original files stay in the project, so that the dataset can be prepared from them again. The
// user can delete them, and has to confirm this.
import { useState } from 'react';
import { editsInWords } from '@/entities/dataset/editsInWords';
import { useDataFiles, useDeleteDataFile } from '@/entities/dataset/files';
import type { KindInfo } from '@/entities/dataset/kinds';
import { draftOfPreparation, originalsOf } from '@/entities/dataset/preparation';
import { inProject } from '@/entities/project/paths';
import type { PreparationRecord } from '@/shared/api/contract';
import { whenInFull } from '@/shared/lib/format';
import { Button } from '@/shared/ui/button/Button';
import { FormDialog } from '@/shared/ui/overlay/Dialog';
import { Failure } from '@/shared/ui/state/Note';
import styles from './MadeFrom.module.css';
import { useAxisChoices } from './Spectral';

export function MadeFrom({
  project,
  info,
  dataset,
  record,
}: {
  project: string;
  info: KindInfo;
  dataset: Record<string, unknown>;
  // The record of the preparation of the files; null if they were not prepared
  record: PreparationRecord | null;
}) {
  const originals = record ? originalsOf(record) : [];
  const known = useDataFiles(originals.map((file) => ({ file })));
  const remove = useDeleteDataFile();
  const [confirming, setConfirming] = useState(false);
  const kinds = useAxisChoices('kind');
  // Files without a record count as original files, even if their names look like those of copies
  if (record === null) return <p className={styles.made}>Original files</p>;
  const lines = editsInWords(info, draftOfPreparation(info, dataset, record, project), kinds);
  const present = originals.filter((path) => !known(path).error);
  const one = present.length === 1;
  const deleteAll = async () => {
    for (const path of present) await remove.mutateAsync(path).catch(() => undefined);
    setConfirming(false);
  };
  return (
    <div className={styles.made}>
      <p>Prepared {whenInFull(record.time)} from</p>
      {originals.map((path) => (
        <p
          key={path}
          className={styles.original}
          data-gone={known(path).error ? true : undefined}
          title={path}
        >
          {inProject(path, project)}
          {known(path).error && <span>, deleted</span>}
        </p>
      ))}
      {(lines.length > 0 ? lines : ['No edits']).map((line) => (
        <p key={line}>{line}</p>
      ))}
      {present.length > 0 && (
        <Button kind="link" bad onClick={() => setConfirming(true)}>
          Delete {one ? 'original' : 'originals'}…
        </Button>
      )}
      {remove.error && <Failure>{remove.error.message}</Failure>}
      {confirming && (
        <FormDialog
          title={one ? 'Delete original' : `Delete ${present.length} originals`}
          action="Delete"
          kind="danger"
          disabled={remove.isPending}
          onSubmit={() => void deleteAll()}
          onClose={() => setConfirming(false)}
        >
          {present.map((path) => (
            <p key={path}>
              <code>{inProject(path, project)}</code>
            </p>
          ))}
          <p>
            The dataset keeps its copies. It cannot be prepared again from {one ? 'it' : 'them'}.
          </p>
        </FormDialog>
      )}
    </div>
  );
}
