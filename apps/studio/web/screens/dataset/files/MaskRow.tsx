import { MASK_KINDS, type FileArray } from '@/entities/dataset/item';
import { withFile, withPlane } from '@/entities/dataset/itemFiles';
import { maskKindOf } from '@/entities/dataset/resolved';
import { Segments } from '@/shared/ui/field/Segments';
import { CompanionLines } from './CompanionLines';
import { FileRow } from './FileRow';
import { dataOf, readFileOf } from './itemData';
import type { ItemRowProps } from './ItemRows';

// The mask of an item, and what it marks where it is not 0
export function MaskRow({ project, itemKey, mapName, item, arrays, onChange }: ItemRowProps) {
  const path = [itemKey, 'mask'];
  const file = readFileOf('mask', item, arrays);
  const maskKind = maskKindOf(item, arrays);
  const setFile = (next: FileArray | undefined) => onChange?.(withFile(item, 'mask', next));
  return (
    <FileRow
      title="Mask"
      of={mapName}
      path={path}
      project={project}
      onFile={onChange && ((next) => setFile({ file: next }))}
      onRemove={onChange && file.chosen ? () => setFile(undefined) : undefined}
    >
      {(sources) => (
        <CompanionLines
          name="mask"
          path={path}
          file={file}
          data={dataOf(item, arrays)}
          sources={sources}
          onFile={setFile}
          onPlane={(plane) => onChange?.(withPlane(item, arrays, 'mask', plane))}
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
                onChange={(next) => onChange?.({ ...item, maskKind: next })}
              />
            ),
          }}
        />
      )}
    </FileRow>
  );
}
