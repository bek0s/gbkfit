import { arrayRef } from '@/entities/dataset/arrays';
import { useDataFile } from '@/entities/dataset/files';
import { useProjectPath } from '@/entities/location/pageLocation';
import { inProject, inWorkspace } from '@/entities/project/paths';
import {
  ArrayButton,
  FileLine,
  FileLines,
  SourceButton,
  sourceEntries,
} from '@/features/data-files/FileEditor';
import { useFileSource } from '@/features/data-files/FileSources';
import { isObject } from '@/shared/lib/options';
import { RemoveButton } from '@/shared/ui/button/RemoveButton';
import type { InputProps } from '../option';
import styles from './FileInput.module.css';

// The input of an option that is a file of the project, given by its path, or by its path and its
// HDU. The user can take another file from the workspace or from this computer. For a file with
// several arrays, a menu chooses the array.
export function FileInput({ value, onChange }: Pick<InputProps<'file'>, 'value' | 'onChange'>) {
  const project = useProjectPath();
  const { file, hdu } = isObject(value) ? value : { file: value, hdu: undefined };
  const path = typeof file === 'string' ? file : null;
  const arrays = useDataFile(path === null ? null : inWorkspace(path, project)).data?.arrays ?? [];
  const chosen = arrays.find((array) => array.name === hdu || array.index === hdu) ?? arrays[0];
  const source = useFileSource(project, (next) => onChange(inProject(next, project)));
  return (
    <div className={styles.file}>
      <FileLines>
        <FileLine>
          <SourceButton
            file={path ?? undefined}
            label="Where the file comes from"
            entries={sourceEntries(source)}
          />
        </FileLine>
        {path !== null && arrays.length > 1 && (
          <FileLine>
            <ArrayButton
              arrays={arrays}
              current={chosen}
              label="The array of the file"
              onChoose={(array) => {
                const ref = arrayRef(arrays, array);
                onChange(ref === undefined ? path : { file: path, hdu: ref });
              }}
            />
          </FileLine>
        )}
      </FileLines>
      {path !== null && (
        <RemoveButton label="Remove the file" onClick={() => onChange(undefined)} />
      )}
      {source.status}
      {source.hidden}
    </div>
  );
}
