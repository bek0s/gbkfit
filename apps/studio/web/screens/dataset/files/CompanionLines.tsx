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

// How a companion is read, e.g. what the errors are
interface Reading {
  path: Path;
  // As text, and what is asked for while it is needed and not said
  fact?: string;
  asked?: string;
  control: ReactNode;
  // Of the control
  label?: string;
}

export interface CompanionProps {
  // What it is to the data, e.g. 'errors', in the names of its menus
  name: string;
  path: Path;
  file: ReadFile;
  data: ItemData;
  // null: it is only read
  sources: Sources | null;
  onFile: (file: FileArray) => void;
  onPlane: (plane: number) => void;
  // Where it can come from, if not only from a file (see companionEntries)
  entries?: MenuEntry[];
  // Where it comes from without a file, in words
  source?: string;
  reading?: Reading;
  // Beside the control of how it is read, and under all its lines
  beside?: ReactNode;
  children?: ReactNode;
}

// What goes with the data, their errors, their mask or the footprint: where it comes
// from, its array of several, and how it is read. It can come from an array of the file
// of the data.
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

// Where a companion can come from: a file, or an array of the file of the data, which,
// as there can be many, are last; and the ways of its own, before and after the files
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

// The array that the data have, which nothing else can
const takenBy = ({ array }: ItemData) => array && { array, by: 'the data' };
