// How a dataset of the project was made, in its sheet: of its files as
// they are, or of copies that prep made (as the server recorded it): from
// which original files, with which edits, and when. The originals stay in
// the project, so that the dataset can be prepared again from them (Edit);
// they can be deleted, once it is confirmed.
import { useState } from 'react';
import {
  draftOfPreparation,
  editsInWords,
  type KindInfo,
  type Preparation,
} from '@/entities/dataset/dataset';
import { useDeleteDataFile } from '@/entities/dataset/files';
import { inProject } from '@/entities/project/paths';
import { useDescriptions } from '@/shared/api/queries';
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
  // How its files were prepared (null: they were not)
  record: Preparation | null;
}) {
  const originals = record ? originalsOf(record) : [];
  const describe = useDescriptions(originals.map((path) => ({ path })));
  const remove = useDeleteDataFile();
  const [confirming, setConfirming] = useState(false);
  const kinds = useAxisChoices('kind');
  // (no record of a preparation: its files as they are; nothing is read
  // from their names)
  if (record === null) return <p className={styles.made}>Original files</p>;
  const lines = editsInWords(info, draftOfPreparation(info, dataset, record, project), kinds);
  const present = originals.filter((path) => !describe(path).error);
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
          data-gone={describe(path).error ? true : undefined}
          title={path}
        >
          {inProject(path, project)}
          {describe(path).error && <span>, deleted</span>}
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

// The original files of a preparation (paths of the workspace), each once
export function originalsOf(record: Preparation): string[] {
  const paths = ['file_d', 'file_e', 'file_m'].flatMap((key) => {
    const value = record.options[key];
    const list = Array.isArray(value) ? value : [value];
    return list.flatMap((item) =>
      typeof item === 'string'
        ? [item]
        : item && typeof item === 'object' && 'file' in item
          ? [String(item.file)]
          : [],
    );
  });
  return [...new Set(paths)];
}

// The files a preparation wrote (paths of the workspace)
export function preparedFilesOf(record: Preparation): string[] {
  return Object.values(record.files).flatMap((value) =>
    Array.isArray(value) ? value.filter((path): path is string => path !== null) : [value],
  );
}
