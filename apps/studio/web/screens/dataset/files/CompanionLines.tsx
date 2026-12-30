import type { ReactNode } from 'react';
import { imagesOf } from '@/entities/dataset/arrays';
import type { FileArray } from '@/entities/dataset/item';
import { fileArray } from '@/entities/dataset/itemFiles';
import {
  ArrayButton,
  arrayEntries,
  FileLine,
  FilePair,
  PlaneButton,
  SourceButton,
  sourceEntries,
} from '@/features/data-files/FileEditor';
import type { Path } from '@/shared/lib/options';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { useProblemsAt } from '@/shared/ui/state/ProblemsProvider';
import type { Sources } from './FileRow';
import type { ItemData, ReadFile } from './itemData';
import { ReadSummary } from './ReadSummary';

// The option that says how a companion is read, e.g. whether the errors are σ or σ²
interface Reading {
  path: Path;
  // For a row that is only read: the value of the option as text, and the question that is shown if
  // the value is needed but missing
  fact?: string;
  asked?: string;
  control: ReactNode;
  // The label of the control
  label?: string;
}

export interface CompanionProps {
  // The name of the companion for the labels of its menus, e.g. 'errors'
  name: string;
  path: Path;
  file: ReadFile;
  data: ItemData;
  // The ways to give a file; null if the row is only read
  sources: Sources | null;
  onFile: (file: FileArray) => void;
  onPlane: (plane: number) => void;
  // The entries of the menu of the source, if the companion can also come from something other than
  // a file (see companionEntries)
  entries?: MenuEntry[];
  // The text for a source that is not a file, e.g. 'The noise added'
  source?: string;
  reading?: Reading;
  // Shown beside the control of the option, and below all lines
  beside?: ReactNode;
  children?: ReactNode;
}

// The lines of a companion of the data, which is the errors, the mask or the footprint. The lines
// have the source, the array and the plane if there are several, and the option that says how the
// companion is read. The source can be another array of the data file.
export function CompanionLines({
  name,
  path,
  file,
  data,
  sources,
  onFile,
  onPlane,
  entries,
  source,
  reading,
  beside,
  children,
}: CompanionProps) {
  const ofFile = useProblemsAt(path, true);
  const ofPlane = useProblemsAt([...path, 'plane']);
  const ofReading = useProblemsAt(reading?.path ?? null);
  if (sources === null)
    return (
      <ReadSummary
        path={path}
        file={file}
        fact={reading?.fact}
        factPath={reading?.path}
        asked={reading?.asked}
      />
    );
  const { chosen, inFile, found } = file;
  const isOfSeveral = inFile !== undefined && inFile.length > 1;
  const origin = (
    <FileLine>
      <SourceButton
        file={chosen?.file}
        text={source}
        label={originLabel(name)}
        entries={entries ?? companionEntries({ file, data, sources, onFile })}
        marked={isOfSeveral ? null : ofFile}
      />
    </FileLine>
  );
  if (!chosen) return origin;
  return (
    <>
      {origin}
      {(isOfSeveral || reading || imagesOf(found).length > 0) && (
        <FileLine>
          {isOfSeveral && (
            <ArrayButton
              arrays={inFile}
              current={found}
              label={`The array of the ${name}`}
              taken={chosen.file === data.file ? takenBy(data) : undefined}
              marked={ofFile}
              onChoose={(array) => onFile(fileArray(chosen.file, inFile, array, data))}
            />
          )}
          <PlaneButton
            array={found}
            plane={chosen.plane}
            label={`The plane of the ${name}`}
            marked={ofPlane}
            onChoose={onPlane}
          />
          {reading && (
            <FilePair label={reading.label} marked={ofReading}>
              {reading.control}
            </FilePair>
          )}
          {beside}
        </FileLine>
      )}
      {children}
    </>
  );
}

// The entries of the menu of the source of a companion. `before` and `after` are entries around
// those for a file. The arrays of the data file come last, because there can be many.
export function companionEntries({
  file: { chosen, found },
  data,
  sources,
  onFile,
  before = [],
  after = [],
}: Pick<CompanionProps, 'file' | 'data' | 'onFile'> & {
  sources: Sources;
  before?: MenuEntry[];
  after?: MenuEntry[];
}): MenuEntry[] {
  const { file: dataFile, arrays } = data;
  const ofData =
    dataFile === undefined || arrays.length < 2
      ? []
      : [
          { section: 'Arrays of the data file' },
          ...arrayEntries(
            arrays,
            chosen?.file === dataFile ? found : undefined,
            (array) => onFile(fileArray(dataFile, arrays, array, data)),
            takenBy(data),
          ),
        ];
  return [...before, ...sourceEntries(sources), ...after, ...ofData];
}

export const originLabel = (name: string) =>
  `Where the ${name} come${name.endsWith('s') ? '' : 's'} from`;

// The array of the data, which no companion can use
const takenBy = ({ array }: ItemData) => array && { array, by: 'the data' };
