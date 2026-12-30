import type { DatasetItem } from '@/entities/dataset/item';
import { slotName, type ItemSlot } from '@/entities/dataset/kinds';
import { errorsMadeFrom } from '@/entities/dataset/preparation';
import { NO_ARRAYS, type Arrays, type Resolved } from '@/entities/dataset/resolved';
import { DataRow } from './DataRow';
import { ErrorsRow } from './ErrorsRow';
import type { OtherMap } from './itemData';
import { MaskRow } from './MaskRow';

// What each row of an item takes
export interface ItemRowProps {
  project: string;
  // The key of its slot, which the paths of its problems start with
  itemKey: string;
  // What it is called, of a dataset of maps
  mapName: string | undefined;
  item: DatasetItem;
  arrays: Arrays;
  // Edits it as it is by then; none: it is only read
  onEdit: ((edit: (item: DatasetItem) => DatasetItem) => void) | undefined;
}

// What an item of a dataset, its cube, its image or one of its maps, is read from: its
// data, their errors and their mask, a row each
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
  // Whether its data are asked for, as nothing of the dataset is given
  isNeeded: boolean;
  onEdit?: (edit: (item: DatasetItem) => DatasetItem) => void;
  // Has the errors of a cube made from its noise, or not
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
