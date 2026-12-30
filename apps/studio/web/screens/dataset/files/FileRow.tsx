import type { ReactNode } from 'react';
import { FileLines } from '@/features/data-files/FileEditor';
import { useFileSource, type FileSource } from '@/features/data-files/FileSources';
import type { Path } from '@/shared/lib/options';
import { RemoveButton } from '@/shared/ui/button/RemoveButton';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { RowName } from '../RowName';
import styles from './FileRow.module.css';

// The ways to give a file, which comes from the workspace or from this computer
export type Sources = Pick<FileSource, 'fromWorkspace' | 'fromComputer'>;

// A row of the files of a dataset. It has the name, the lines with what the row reads, and a button
// that removes it. The row shows the problems of its path. The progress of the copy of a chosen
// file is shown below the lines.
export function FileRow({
  title,
  of,
  path,
  catches,
  project,
  onFile,
  onRemove,
  children,
}: {
  title: string;
  // The name of the map, for the labels of the problems and the dialog; undefined if the dataset is
  // not one of moment maps
  of?: string;
  path: Path;
  catches?: Path;
  project: string;
  // Takes the path of the copy of the chosen file; undefined if the row is only read
  onFile?: (file: string) => void;
  onRemove?: () => void;
  // Returns the lines. `sources` is null if the row is only read.
  children: (sources: Sources | null) => ReactNode;
}) {
  const role = title.toLowerCase();
  const source = useFileSource(
    project,
    (file) => onFile?.(file),
    `Choose ${role} file${of ? ` of ${of}` : ''}`,
  );
  return (
    <ProblemField
      path={path}
      catches={catches}
      label={of ? `${of} › ${title}` : title}
      className={styles.row}
    >
      <div className={styles.line}>
        <RowName>{title}</RowName>
        <FileLines>{children(onFile ? source : null)}</FileLines>
        {onRemove && <RemoveButton faint label={`Remove ${role}`} onClick={onRemove} />}
      </div>
      {source.status}
      {source.hidden}
    </ProblemField>
  );
}
