import { imagesOf, sameImages } from '@/entities/dataset/arrays';
import type { FileArray } from '@/entities/dataset/item';
import { fileArray, withFile, withPlane } from '@/entities/dataset/itemFiles';
import {
  ArrayButton,
  FileLine,
  FilePair,
  PlaneButton,
  SourceButton,
  sourceEntries,
} from '@/features/data-files/FileEditor';
import type { DataArray } from '@/shared/api/contract';
import type { Path } from '@/shared/lib/options';
import { InputBox } from '@/shared/ui/field/Box';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { useProblemsAt } from '@/shared/ui/state/ProblemsProvider';
import type { ItemRowProps } from './DatasetItemRows';
import { FileRow, type Sources } from './FileRow';
import { dataOf, readFileOf, type OtherMap, type ReadFile } from './itemData';
import { ReadSummary } from './ReadSummary';

// The data of an item
export function DataRow({
  project,
  itemKey,
  mapName,
  item,
  arrays,
  others,
  isNeeded,
  onEdit,
}: ItemRowProps & {
  // The other maps of the dataset that have data
  others: OtherMap[];
  // Whether they are asked for, as nothing of the dataset is given
  isNeeded: boolean;
}) {
  const path = [itemKey, 'data'];
  const unitPath = [itemKey, 'unit'];
  const file = readFileOf('data', item, arrays);
  const setFile = (next: FileArray | undefined) => onEdit?.((now) => withFile(now, 'data', next));
  // The array is on the image that the one before it was on, or else on that of another
  // map, e.g. of the same line
  const setArray = (array: DataArray) => {
    const own = dataOf(item, arrays);
    const like =
      [own, ...others].find((each) => each.plane !== undefined && sameImages(each.array, array)) ??
      own;
    if (own.file !== undefined) setFile(fileArray(own.file, own.arrays, array, like));
  };
  return (
    <FileRow
      title="Data"
      of={mapName}
      path={path}
      catches={[itemKey]}
      project={project}
      onFile={onEdit && ((next) => setFile({ file: next }))}
      onRemove={onEdit && file.chosen ? () => setFile(undefined) : undefined}
    >
      {(sources) =>
        sources === null ? (
          <ReadSummary
            path={path}
            file={file}
            fact={item.unit || undefined}
            factPath={unitPath}
            headerFact={file.found?.unit ?? undefined}
            asked="unit?"
          />
        ) : (
          <DataLines
            path={path}
            unitPath={unitPath}
            file={file}
            unit={item.unit}
            sources={sources}
            others={others}
            isNeeded={isNeeded}
            onFile={(next) => setFile({ file: next })}
            onArray={setArray}
            onPlane={(plane) => onEdit?.((now) => withPlane(now, arrays, 'data', plane))}
            onUnit={(unit) => onEdit?.((now) => ({ ...now, unit }))}
          />
        )
      }
    </FileRow>
  );
}

// Where the data come from, their array of several, and their unit while it is needed:
// one is given, or the library finds a problem of it. That of their header is then the
// placeholder of its field.
function DataLines({
  path,
  unitPath,
  file: { chosen, inFile, found },
  unit,
  sources,
  others,
  isNeeded,
  onFile,
  onArray,
  onPlane,
  onUnit,
}: {
  path: Path;
  unitPath: Path;
  file: ReadFile;
  unit: string;
  sources: Sources;
  others: OtherMap[];
  isNeeded: boolean;
  onFile: (file: string) => void;
  onArray: (array: DataArray) => void;
  onPlane: (plane: number) => void;
  onUnit: (unit: string) => void;
}) {
  const ofFile = useProblemsAt(path, true);
  const ofPlane = useProblemsAt([...path, 'plane']);
  const ofUnit = useProblemsAt(unitPath);
  const isOfSeveral = inFile !== undefined && inFile.length > 1;
  const hasImages = imagesOf(found).length > 0;
  return (
    <>
      <FileLine>
        <SourceButton
          file={chosen?.file}
          label="Where the data come from"
          entries={[...otherFiles(others, chosen?.file, onFile), ...sourceEntries(sources)]}
          marked={isNeeded ? 'error' : isOfSeveral ? null : ofFile}
        />
      </FileLine>
      {chosen && (isOfSeveral || hasImages) && (
        <FileLine>
          {isOfSeveral && (
            <ArrayButton
              arrays={inFile}
              current={found}
              label="The array of the data"
              marked={ofFile ?? (hasImages ? null : ofPlane)}
              onChoose={onArray}
            />
          )}
          <PlaneButton
            array={found}
            plane={chosen.plane}
            label="The plane of the data"
            marked={ofPlane}
            onChoose={onPlane}
          />
        </FileLine>
      )}
      {chosen && (unit !== '' || ofUnit !== null) && (
        <FileLine>
          <FilePair label="unit" wide marked={ofUnit}>
            <InputBox
              kind="text"
              value={unit}
              placeholder={found?.unit ?? 'FITS unit'}
              aria-label="The unit of the values"
              onChange={(event) => onUnit(event.target.value)}
            />
          </FilePair>
        </FileLine>
      )}
    </>
  );
}

// The files of the other maps, one of which can hold them all, as entries of a menu
function otherFiles(
  others: OtherMap[],
  current: string | undefined,
  onFile: (file: string) => void,
): MenuEntry[] {
  const files = new Set(others.flatMap(({ file }) => (file === current ? [] : (file ?? []))));
  return [...files].map((file) => {
    const names = others.filter((other) => other.file === file).map(({ name }) => name);
    return {
      label: file.split('/').pop()!,
      description: `The file of ${names.join(', ').toLowerCase()}`,
      onClick: () => onFile(file),
    };
  });
}
