import type { DatasetItem } from '@/entities/dataset/item';
import { slotName, type ItemSlot } from '@/entities/dataset/kinds';
import { errorsMadeFrom } from '@/entities/dataset/preparation';
import { NO_ARRAYS, type Arrays, type Resolved } from '@/entities/dataset/resolved';
import { DataRow } from './DataRow';
import { ErrorsRow } from './ErrorsRow';
import type { OtherMap } from './itemData';
import { MaskRow } from './MaskRow';

// The props that all rows of an item have
export interface ItemRowProps {
  project: string;
  // The key of the slot of the item, with which the paths of its problems start
  itemKey: string;
  // The name of the map; undefined if the dataset is not one of moment maps
  mapName: string | undefined;
  item: DatasetItem;
  arrays: Arrays;
  // Takes a function that changes the latest item; undefined if the row is only read
  onEdit: ((edit: (item: DatasetItem) => DatasetItem) => void) | undefined;
}

// The rows of an item of a dataset, which is a cube, a flux map or a moment map. The data, the
// errors and the mask have a row each.
export function DatasetItemRows({
  project,
  resolved,
  slot,
  others = [],
  isNeeded,
  onEdit,
  onMade,
}: {
  project: string;
  resolved: Resolved;
  slot: ItemSlot;
  // The other maps of the dataset that have data
  others?: OtherMap[];
  // Whether the row asks for data, because the dataset has no files yet
  isNeeded: boolean;
  onEdit?: (edit: (item: DatasetItem) => DatasetItem) => void;
  // Sets whether the errors of a cube are made from its noise
  onMade?: (isFromNoise: boolean) => void;
}) {
  const { kind, draft, arrays } = resolved;
  const row: ItemRowProps = {
    project,
    itemKey: slot.key,
    mapName: kind === 'moments' ? slotName(slot) : undefined,
    item: draft.items[slot.key],
    arrays: arrays[slot.key] ?? NO_ARRAYS,
    onEdit,
  };
  return (
    <>
      <DataRow {...row} others={others} isNeeded={isNeeded} />
      <ErrorsRow {...row} kind={kind} made={errorsMadeFrom(resolved)} onMade={onMade} />
      <MaskRow {...row} />
    </>
  );
}
