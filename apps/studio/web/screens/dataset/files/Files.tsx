// The files of a dataset, a section of its sheet: for each item, the cube, the image or
// each of the maps, its data, their errors and its mask, a row each, and the footprint
// of the dataset. A row says what it reads, a line a fact: where it comes from, its
// array of several, and how it is read. Each fact is set where it is said: by the menu
// that its text opens, or by a small control in the line. The project keeps a copy of
// each file.
import { presentSlots } from '@/entities/dataset/draft';
import { isEmpty, type FileArray, type DatasetItem } from '@/entities/dataset/item';
import { slotName, type ItemSlot } from '@/entities/dataset/kinds';
import type { PrepEdits } from '@/entities/dataset/prepEdits';
import type { Resolved } from '@/entities/dataset/resolved';
import { useKindInfo } from '@/entities/dataset/useKindInfo';
import { partColour } from '@/shared/design/palette';
import { Button } from '@/shared/ui/button/Button';
import { Menu } from '@/shared/ui/overlay/Menu';
import { Parts } from '@/shared/ui/sheet/Part';
import { Section } from '@/shared/ui/sheet/Section';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { DatasetItemRows } from './DatasetItemRows';
import styles from './Files.module.css';
import { FootprintRow } from './FootprintRow';
import { dataOf, type OtherMap } from './itemData';
import { MapPart } from './MapPart';

export function Files({
  project,
  resolved,
  onItem,
  onAdd,
  onRemove,
  onFootprint,
  onEdits,
}: {
  project: string;
  resolved: Resolved;
  // What edits an item, adds a map and takes one out; none: they are only read
  onItem?: (key: string, edit: (item: DatasetItem) => DatasetItem) => void;
  onAdd?: (key: string) => void;
  onRemove?: (key: string) => void;
  onFootprint?: (file: FileArray | undefined) => void;
  // What changes the edits of the data, which the errors of a cube can come from
  onEdits?: (changed: Partial<PrepEdits>) => void;
}) {
  const { kind, draft, arrays } = resolved;
  const info = useKindInfo(kind);
  const slots = info ? presentSlots(info, draft) : [];
  const isNeeded = slots.every((slot) => isEmpty(draft.items[slot.key]));
  const rowsOf = (slot: ItemSlot) => ({
    project,
    resolved,
    slot,
    isNeeded,
    onEdit: onItem && ((edit: (item: DatasetItem) => DatasetItem) => onItem(slot.key, edit)),
  });
  const footprint = <FootprintRow project={project} resolved={resolved} onFile={onFootprint} />;
  if (kind !== 'moments')
    return (
      <Section id="ds-files" title="Files">
        {slots.map((slot) => (
          <div key={slot.key}>
            <DatasetItemRows
              {...rowsOf(slot)}
              onMade={
                kind === 'cube' && onEdits ? (noise) => onEdits({ noise, added: '' }) : undefined
              }
            />
          </div>
        ))}
        {footprint}
      </Section>
    );

  const maps = slots.map((slot): OtherMap => ({
    name: slotName(slot),
    ...dataOf(draft.items[slot.key], arrays[slot.key]),
  }));
  const read = maps.filter((map) => map.file !== undefined);
  const absent = (info?.slots ?? []).filter((slot) => !slots.includes(slot));
  return (
    <Section
      id="ds-files"
      title="Files"
      note={read.length > 0 && `${read.length} ${read.length === 1 ? 'map' : 'maps'}`}
      actions={
        onAdd &&
        absent.length > 0 && (
          <Menu
            label="Add map"
            side="end"
            entries={absent.map((slot) => ({
              label: slotName(slot),
              onClick: () => onAdd(slot.key),
            }))}
            target={<Button kind="small">+ Add map</Button>}
          />
        )
      }
    >
      <Parts className={styles.maps}>
        <ProblemField path={['files']} label="Files">
          {slots.map((slot, i) => (
            <MapPart
              key={slot.key}
              id={`ds-map-${slot.key}`}
              colour={partColour(i)}
              map={maps[i]}
              onRemove={onRemove && (() => onRemove(slot.key))}
            >
              <DatasetItemRows {...rowsOf(slot)} others={read.filter((map) => map !== maps[i])} />
            </MapPart>
          ))}
        </ProblemField>
      </Parts>
      {footprint}
    </Section>
  );
}
