// The kinds of dataset that the Studio makes, a cube, a flux map or moment maps, and the
// places for items that each has.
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
import { momentOfItem, type Moment } from './moments';

export type DatasetKind = 'cube' | 'moments' | 'image';

interface KindFacts {
  kind: DatasetKind;
  // The type of the dataset in GBKFIT, whose title is the library's, and the task of prep
  // of its files
  type: string;
  task: PreparationTask;
  // The number of axes of its data
  ndim: 2 | 3;
  // The items a new dataset starts with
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

// A place for an item in a dataset of a kind
export interface ItemSlot {
  // Its key in a draft, which for moment maps is that of the options of the dataset too
  key: string;
  // Of a moment map, the library's
  title: string;
  // What the page names a moment map by, where it has a name for it
  quantity?: string;
  // How the colours of its map run
  colours: Moment['colours'];
}

// The slot of a flux map has the key that the library's dataset has for it, by which the
// server gives its values
const ONLY_SLOT: Record<Exclude<DatasetKind, 'moments'>, ItemSlot> = {
  cube: { key: 'cube', title: 'Cube', colours: 'sequential' },
  image: { key: 'brightness', title: 'Flux', colours: 'sequential' },
};

// A kind with the slots of its items, in their order
export interface KindInfo extends KindFacts {
  slots: ItemSlot[];
}

// Those of moment maps are the data items of the library's dataset of moments, in its order
// and with its titles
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

// The options of a type of dataset that each hold a data item, in its order: those whose
// value is a record of files with data, as each map of a dataset of moments
function dataItemsOf(type: Schema | undefined, defs: Defs): [string, Schema][] {
  const forms = (node: Schema) =>
    ((node.anyOf as Schema[] | undefined) ?? [node]).map((form) => resolveRef(form, defs));
  return Object.entries(propertiesOf(type)).filter(([, node]) =>
    forms(node).some((form) => requiredOf(form).includes('data')),
  );
}

// The title of a slot in a sentence or a heading, as 'Moment 1 · Velocity'
export function itemSlotTitle(slot: ItemSlot): string {
  return slot.quantity ? `${slot.title} · ${slot.quantity}` : slot.title;
}

// The name of a slot among those of its dataset, as 'Velocity' or 'Moment 3'
export function slotName(slot: ItemSlot): string {
  return slot.quantity ?? slot.title;
}
