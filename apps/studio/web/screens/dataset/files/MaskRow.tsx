import { MASK_KINDS, type FileArray } from '@/entities/dataset/item';
import { withFile, withPlane } from '@/entities/dataset/itemFiles';
import { maskKindOf } from '@/entities/dataset/resolved';
import { Segments } from '@/shared/ui/field/Segments';
import { CompanionLines } from './CompanionLines';
import type { ItemRowProps } from './DatasetItemRows';
import { FileRow } from './FileRow';
import { dataOf, readFileOf } from './itemData';

// The row of the mask of an item, with the meaning of the pixels that are not 0
export function MaskRow({ project, itemKey, mapName, item, arrays, onEdit }: ItemRowProps) {
  const path = [itemKey, 'mask'];
  const file = readFileOf('mask', item, arrays);
  const maskKind = maskKindOf(item, arrays);
  const setFile = (next: FileArray | undefined) => onEdit?.((now) => withFile(now, 'mask', next));
  return (
    <FileRow
      title="Mask"
      of={mapName}
      path={path}
      project={project}
      onFile={onEdit && ((next) => setFile({ file: next }))}
      onRemove={onEdit && file.chosen ? () => setFile(undefined) : undefined}
    >
      {(sources) => (
        <CompanionLines
          name="mask"
          path={path}
          file={file}
          data={dataOf(item, arrays)}
          sources={sources}
          onFile={setFile}
          onPlane={(plane) => onEdit?.((now) => withPlane(now, arrays, 'mask', plane))}
          reading={{
            path: [itemKey, 'mask_kind'],
            fact: MASK_KINDS.find((each) => each.kind === maskKind)?.fact,
            label: '≠ 0',
            control: (
              <Segments
                size="small"
                options={MASK_KINDS.map(({ kind, text }) => ({
                  value: kind,
                  label: text.split(' ')[0].toLowerCase(),
                  title: text,
                }))}
                value={maskKind}
                label="What the mask marks where it is not 0"
                onChange={(next) => onEdit?.((now) => ({ ...now, maskKind: next }))}
              />
            ),
          }}
        />
      )}
    </FileRow>
  );
}
