import type { ReactNode } from 'react';
import { FileLines } from '@/features/data-files/FileEditor';
import { useFileSource, type FileSource } from '@/features/data-files/FileSources';
import type { Path } from '@/shared/lib/options';
import { RemoveButton } from '@/shared/ui/button/RemoveButton';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { RowName } from '../RowName';
import styles from './FileRow.module.css';

// The ways to give a file: of the workspace, or of this computer
export type Sources = Pick<FileSource, 'fromWorkspace' | 'fromComputer'>;

// A row of the files of a dataset: its name, the lines of what it reads and, if
// something is given, what removes it. It is the field of the problems of its path. The
// progress of the copy of a file that is chosen is said under it.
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
  // The map it is of, of several, which its problems name
  of?: string;
  path: Path;
  catches?: Path;
  project: string;
  // Takes the file chosen, by its path in the workspace; none: the row is only read
  onFile?: (file: string) => void;
  onRemove?: () => void;
  // Its lines, given the ways to give a file; null: only read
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
