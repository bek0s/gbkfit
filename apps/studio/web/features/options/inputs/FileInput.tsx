import { arrayRef } from '@/entities/dataset/arrays';
import { isObject } from '@/entities/library/schema';
import { useProjectPath } from '@/entities/project/place';
import {
  ArrayButton,
  FileLine,
  FileLines,
  SourceButton,
  sourceEntries,
} from '@/features/data-files/FileEditor';
import { joinPath } from '@/features/data-files/FilePicker';
import { useFileSource } from '@/features/data-files/FileSources';
import { useDescription } from '@/shared/api/queries';
import { RemoveButton } from '@/shared/ui/button/RemoveButton';
import type { InputProps } from '../option';
import styles from './FileInput.module.css';

// A file of the project, by its path in it, or the file and its array (its HDU):
// where it comes from, the workspace or the computer, and of a file of several
// arrays, which
export function FileInput({ value, onChange }: Pick<InputProps<'file'>, 'value' | 'onChange'>) {
  const project = useProjectPath();
  const { file, hdu } = isObject(value) ? value : { file: value, hdu: undefined };
  const path = typeof file === 'string' ? file : null;
  const arrays = useDescription(path === null ? null : joinPath(project, path)).data ?? [];
  const chosen = arrays.find((array) => array.name === hdu || array.index === hdu) ?? arrays[0];
  const prefix = project === '.' ? '' : `${project}/`;
  const source = useFileSource(project, (next) =>
    onChange(next.startsWith(prefix) ? next.slice(prefix.length) : next),
  );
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
