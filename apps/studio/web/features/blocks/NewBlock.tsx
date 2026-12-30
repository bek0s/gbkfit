// Making things, from anywhere: the New menu of the bar, and what makes a
// new block and opens it, its name to be typed in the bar (a dataset is made
// on a screen of its own, see screens/dataset).
import { useCallback } from 'react';
import { comparisonOf } from '@/entities/comparison/comparison';
import { deviceOf, useLastFitDriver } from '@/entities/library/devices';
import { useDefs, useDevices } from '@/entities/library/queries';
import { startOf } from '@/entities/library/newItems';
import type { Defs } from '@/entities/library/schema';
import { useCreateBlock } from '@/entities/piece/queries';
import { BLOCK_KINDS, type BlockFolder } from '@/entities/project/blockKinds';
import { blockNameOf } from '@/entities/project/names';
import { go, leaveThen, openNew, usePlace } from '@/entities/location/place';
import { takenNames } from '@/entities/project/projectIndex';
import { useProject } from '@/entities/project/queries';
import { UpdateDialog, useOlder } from '@/features/projects/OlderProject';
import { inSentence } from '@/shared/lib/format';
import { freeName } from '@/shared/lib/freeName';
import type { Options } from '@/shared/lib/options';
import { createStore, useStore } from '@/shared/lib/store';
import { Button } from '@/shared/ui/button/Button';
import { PlusIcon } from '@/shared/ui/icons/icons';
import { Caret } from '@/shared/ui/icons/signs';
import { Dialog } from '@/shared/ui/overlay/Dialog';
import { Menu } from '@/shared/ui/overlay/Menu';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Failure } from '@/shared/ui/state/Note';
import { BLOCK_ICONS } from './blockIcons';
import styles from './NewBlock.module.css';

// The folders of the new blocks the menu makes: the data, how they are
// seen, the models, and what puts them together
const MADE: BlockFolder[][] = [
  ['datasets'],
  ['observations', 'psfs', 'lsfs', 'noise'],
  ['galaxies', 'lenses'],
  ['setups', 'fitters', 'comparisons'],
];

// What a new block of a folder starts with (undefined: the template of its
// folder, see the library's project templates, made to be edited by hand),
// from the schema, and where the last fit was chosen to run: a galaxy starts
// empty, its components and its mass added in its sheet; an observation, as
// the library starts a cube, its kind changed in its sheet; a comparison
// compares nothing yet; a fit, nothing yet, its pieces added in its sheet
type Start = (defs: Defs | undefined, driver: Options | null) => Options | undefined;

const fromTemplate: Start = () => undefined;

const STARTS: Record<Exclude<BlockFolder, 'datasets'>, Start> = {
  observations: (defs) => startOf(defs, 'observation', 'pixel_spectra'),
  psfs: fromTemplate,
  lsfs: fromTemplate,
  noise: fromTemplate,
  galaxies: () => ({}),
  lenses: fromTemplate,
  setups: (_, driver) => ({ galaxies: [], observations: [], ...(driver && { driver }) }),
  fitters: fromTemplate,
  comparisons: () => comparisonOf([]),
};

export function NewMenu() {
  const start = useStart();
  const entries: MenuEntry[] = MADE.flatMap((folders, i) => [
    ...(i > 0 ? [{ line: true as const }] : []),
    ...folders.map((folder) => ({
      label: BLOCK_KINDS[folder].one,
      icon: BLOCK_ICONS[folder],
      onClick: () => start(folder),
    })),
  ]);
  return (
    <Menu
      label="New"
      entries={entries}
      target={
        <Button kind="framed" className={styles.new} title="New">
          <PlusIcon />
          <span>New</span>
          <Caret />
        </Button>
      }
    />
  );
}

// The new block that a dialog is about (failed: why it could not be made)
const newBlock = createStore<{ folder: BlockFolder; failed?: string } | null>(null);

// What makes a new block of a folder and opens it, its name to be typed: of
// the options given, or of what its folder starts with (see STARTS), under
// a name like another (by default its kind) that none of them has;
// takesEdits: the options have the edits of the screen, which is left
// without asking. One that cannot be made says so in a dialog.
export function useMake() {
  // (none while Go to finds a project to open)
  const { project } = usePlace();
  const index = useProject(project).data;
  const { mutateAsync: create } = useCreateBlock(project ?? '');
  const devices = useDevices().data ?? [];
  const last = useLastFitDriver();
  const driver = last !== null && deviceOf(devices, last) ? last : null;
  const defs = useDefs();
  return useCallback(
    (
      folder: keyof typeof STARTS,
      options?: Options,
      like = BLOCK_KINDS[folder].one.toLowerCase(),
      takesEdits = false,
    ) => {
      const make = async () => {
        const name = freeName(blockNameOf(like), takenNames(index, folder));
        try {
          await create({ folder, name, content: options ?? STARTS[folder](defs, driver) });
        } catch (error) {
          newBlock.set({ folder, failed: error instanceof Error ? error.message : String(error) });
          return;
        }
        openNew({ folder, name });
      };
      leaveThen(() => void make(), takesEdits);
    },
    [index, create, driver, defs],
  );
}

// What starts a new block of a folder, from anywhere: a dataset on a screen
// of its own; any other, made at once
export function useStart() {
  const make = useMake();
  const older = useOlder();
  return useCallback(
    (folder: BlockFolder) => {
      if (folder === 'datasets') go({ kind: 'new-dataset' });
      else if (older) newBlock.set({ folder });
      else make(folder);
    },
    [make, older],
  );
}

// The dialog of a new block: why it was not made; or in a project made with
// an older GBKFIT, what updates it first
export function NewBlockDialog({ project }: { project: string }) {
  const asked = useStore(newBlock);
  const older = useOlder();
  const close = () => newBlock.set(null);
  if (asked === null) return null;
  if (older) return <UpdateDialog project={project} onClose={close} />;
  return (
    <Dialog title={`No new ${inSentence(BLOCK_KINDS[asked.folder].one)}`} onClose={close}>
      <Failure>{asked.failed}</Failure>
    </Dialog>
  );
}
