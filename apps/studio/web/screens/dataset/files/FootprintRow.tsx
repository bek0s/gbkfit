import type { FileArray } from '@/entities/dataset/item';
import type { Resolved } from '@/entities/dataset/resolved';
import { CompanionLines } from './CompanionLines';
import { FileRow } from './FileRow';
import { dataOf } from './itemData';

const PATH = ['footprint'];

// The row of the footprint of a dataset, which all items share. The menu offers the arrays of the
// data file of the first item.
export function FootprintRow({
  project,
  resolved: { slots, draft, arrays, footprint },
  onFile,
}: {
  project: string;
  resolved: Resolved;
  // Takes the file; undefined if the row is only read
  onFile?: (file: FileArray | undefined) => void;
}) {
  const first = slots[0]?.key;
  const chosen = draft.footprint;
  return (
    <FileRow
      title="Footprint"
      path={PATH}
      project={project}
      onFile={onFile && ((file) => onFile({ file }))}
      onRemove={onFile && chosen ? () => onFile(undefined) : undefined}
    >
      {(sources) => (
        <CompanionLines
          name="footprint"
          path={PATH}
          file={{ chosen, inFile: chosen && footprint.inFile, found: footprint.found }}
          data={dataOf(draft.items[first], arrays[first])}
          sources={sources}
          onFile={(file) => onFile?.(file)}
          onPlane={(plane) => chosen && onFile?.({ ...chosen, plane })}
        />
      )}
    </FileRow>
  );
}
