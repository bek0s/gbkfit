// Making things, from anywhere: the New menu of the bar, and what makes a
// new block and opens it, its name to be typed in the bar (a dataset is made
// on a screen of its own, see screens/dataset).
import { useCallback } from 'react';
import { comparisonOf } from '@/entities/comparison/comparison';
import { deviceOf, useLastFitDriver } from '@/entities/library/devices';
import { startOf, type Defs } from '@/entities/library/schema';
import { freeName } from '@/entities/project/names';
import { kindOf } from '@/entities/project/sections';
import { useStudio } from '@/entities/project/studio';
import { UpdateDialog, useOlder } from '@/features/projects/OlderProject';
import { useCreateBlock, useDevices, useProject, useSchema } from '@/shared/api/queries';
import { inSentence } from '@/shared/lib/format';
import { createStore, useStore } from '@/shared/lib/store';
import { Caret } from '@/shared/ui/button/buttons';
import { PlusIcon } from '@/shared/ui/icons/icons';
import { Dialog, DropMenu, type MenuEntry } from '@/shared/ui/overlay/overlays';
import { BLOCK_ICONS } from './blockIcons';

// The folders of the new blocks the menu makes: the data, how they are
// seen, the models, and what puts them together
const MADE = [
  ['datasets'],
  ['observations', 'psfs', 'lsfs', 'noise'],
  ['galaxies', 'lenses'],
  ['setups', 'fitters', 'comparisons'],
];

export function NewMenu() {
  const start = useStart();
  const entries: MenuEntry[] = MADE.flatMap((folders, i) => [
    ...(i > 0 ? [{ line: true as const }] : []),
    ...folders.map((folder) => ({
      label: kindOf(folder),
      icon: BLOCK_ICONS[folder],
      onClick: () => start(folder),
    })),
  ]);
  return (
    <DropMenu
      label="New"
      entries={entries}
      target={
        <button type="button" className="bar-button bar-new" title="New">
          <PlusIcon />
          <span>New</span>
          <Caret />
        </button>
      }
    />
  );
}

// The new block that a dialog is about (failed: why it could not be made)
const newBlock = createStore<{ folder: string; failed?: string } | null>(null);

// What makes a new block of a folder and opens it, its name to be typed: of
// the options given, or of what its folder starts with (see STARTS), under
// a name like another (by default its kind) that none of them has;
// takesEdits: the options have the edits of the screen, which is left
// without asking. One that cannot be made says so in a dialog.
export function useMake() {
  const { project, goToNew, setUnnamed } = useStudio();
  const pieces = useProject(project).data?.pieces;
  const { mutateAsync: create } = useCreateBlock(project ?? '.');
  const devices = useDevices().data;
  const driver = useLastFitDriver();
  const defs = useSchema().data?.$defs as Defs | undefined;
  return useCallback(
    (
      folder: string,
      options?: Record<string, unknown>,
      like = kindOf(folder).toLowerCase(),
      takesEdits = false,
    ) =>
      goToNew(async () => {
        const name = freeName(like, pieces?.[folder] ?? []);
        const start = () => {
          if (folder === 'observations') return startOf(defs, 'observation', 'pixel_spectra');
          return folder === 'setups' && driver !== null && deviceOf(devices ?? [], driver)
            ? { ...STARTS.setups, driver }
            : STARTS[folder];
        };
        try {
          await create({ folder, name, content: options ?? start() });
        } catch (error) {
          newBlock.set({ folder, failed: error instanceof Error ? error.message : String(error) });
          throw error;
        }
        setUnnamed({ folder, name });
        return { kind: 'block', folder, name };
      }, takesEdits),
    [goToNew, setUnnamed, pieces, create, devices, driver, defs],
  );
}

// What starts a new block of a folder, from anywhere: a dataset on a screen
// of its own; any other, made at once
export function useStart() {
  const { go } = useStudio();
  const make = useMake();
  const older = useOlder();
  return useCallback(
    (folder: string) => {
      if (folder === 'datasets') go({ kind: 'new-dataset' });
      else if (older) newBlock.set({ folder });
      else make(folder);
    },
    [go, make, older],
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
    <Dialog title={`No new ${inSentence(kindOf(asked.folder))}`} onClose={close}>
      <p className="error">{asked.failed}</p>
    </Dialog>
  );
}

// What a new block of a folder starts with, where it is not the template
// of its folder (see the library's project templates, made to be edited
// by hand): a galaxy starts empty, its components and its mass added in
// its sheet; a comparison (of the Studio: it has no template) compares
// nothing yet; a fit, nothing yet, its pieces added in its sheet (it runs
// where the last one was chosen to, see DeviceMenu). An observation starts
// as the library starts a cube, its kind changed in its sheet (see useMake)
const STARTS: Record<string, Record<string, unknown>> = {
  galaxies: {},
  comparisons: comparisonOf([]),
  setups: { galaxies: [], observations: [] },
};
