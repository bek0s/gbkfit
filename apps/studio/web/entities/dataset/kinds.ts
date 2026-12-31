// The kinds of datasets that the Studio can make: a cube, an image, or moment maps. Each kind has
// slots for its items.
import {
  memberOf,
  optionTitle,
  propertiesOf,
  requiredOf,
  resolveRef,
  type Defs,
  type Schema,
} from '@/entities/library/schema';
import type { PreparationTask } from '@/shared/api/contract';
import { momentOfItem, titleOfItem, type Moment } from './moments';

export type DatasetKind = 'cube' | 'moments' | 'image';

interface KindFacts {
  kind: DatasetKind;
  // The type of the dataset in the library, which also has the title, and the task that prepares
  // its files
  type: string;
  task: PreparationTask;
  // The number of axes of the data
  ndim: 2 | 3;
  // The items of a new dataset
  first: string[];
}

export const KINDS: Record<DatasetKind, KindFacts> = {
  cube: {
    kind: 'cube',
    type: 'pixel_spectra',
    task: 'prep_pixel_spectra',
    ndim: 3,
    first: ['cube'],
  },
  image: {
    kind: 'image',
    type: 'pixel_brightness',
    task: 'prep_pixel_brightness',
    ndim: 2,
    first: ['brightness'],
  },
  moments: {
    kind: 'moments',
    type: 'pixel_moments',
    task: 'prep_pixel_moments',
    ndim: 2,
    first: ['moment0', 'moment1', 'moment2'],
  },
};

export function datasetKindOf(type: unknown): DatasetKind | undefined {
  return (Object.keys(KINDS) as DatasetKind[]).find((kind) => KINDS[kind].type === type);
}

// The place of an item in a dataset
export interface ItemSlot {
  // The key of the item in a draft. For moment maps it is also the name of the option.
  key: string;
  // The title from the library
  title: string;
  // The Studio's own name for a moment map, e.g. 'Velocity', if it has one
  quantity?: string;
  // The colour scale of the map
  colours: Moment['colours'];
}

// The key of an image is the name of the item in the library, because the server uses this name
// for the values
const ONLY_SLOT: Record<Exclude<DatasetKind, 'moments'>, ItemSlot> = {
  cube: { key: 'cube', title: 'Cube', colours: 'sequential' },
  image: { key: 'brightness', title: titleOfItem('brightness'), colours: 'sequential' },
};

// A kind with its slots, in their order
export interface KindInfo extends KindFacts {
  slots: ItemSlot[];
}

// The slots of a kind. For moment maps they are the data items of the library's dataset, with the
// library's order and titles.
export function kindInfo(kind: DatasetKind, defs: Defs): KindInfo {
  if (kind !== 'moments') return { ...KINDS[kind], slots: [ONLY_SLOT[kind]] };
  const slots = dataItemsOf(memberOf(defs, 'dataset', KINDS.moments.type), defs).map(
    ([key, node]): ItemSlot => {
      const title = optionTitle(node, key);
      const moment = momentOfItem(key);
      return { key, title, quantity: moment?.title, colours: moment?.colours ?? 'zero' };
    },
  );
  return { ...KINDS.moments, slots };
}

// The options of a type of dataset that hold an item. These options have a set of files that must
// contain data, e.g. each map of a dataset of moments.
function dataItemsOf(type: Schema | undefined, defs: Defs): [string, Schema][] {
  const forms = (node: Schema) =>
    ((node.anyOf as Schema[] | undefined) ?? [node]).map((form) => resolveRef(form, defs));
  return Object.entries(propertiesOf(type)).filter(([, node]) =>
    forms(node).some((form) => requiredOf(form).includes('data')),
  );
}

// The title of a slot in a sentence or a heading, e.g. 'Moment 1 · Velocity'
export function itemSlotTitle(slot: ItemSlot): string {
  return slot.quantity ? `${slot.title} · ${slot.quantity}` : slot.title;
}

// The name of a slot within its dataset, e.g. 'Velocity' or 'Moment 3'
export function slotName(slot: ItemSlot): string {
  return slot.quantity ?? slot.title;
}
