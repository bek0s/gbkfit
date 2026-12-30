// The New menu of the bar, and the function that makes a new piece from any screen. The screen of
// the new piece opens, and the user types its name in the bar. A dataset is made on its own screen
// (see screens/dataset).
import { useCallback } from 'react';
import { comparisonOf } from '@/entities/comparison/comparison';
import { deviceOf, useLastFitDriver } from '@/entities/library/devices';
import { useDefs, useDevices } from '@/entities/library/queries';
import { startOf } from '@/entities/library/newItems';
import type { Defs } from '@/entities/library/schema';
import { useCreatePiece } from '@/entities/piece/queries';
import { PIECE_KINDS, type ScreenFolder } from '@/entities/project/pieceKinds';
import { pieceNameOf } from '@/entities/project/names';
import { go, leaveThen, openNew, usePageLocation } from '@/entities/location/pageLocation';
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
import { PIECE_ICONS } from './pieceIcons';
import styles from './NewPiece.module.css';

// The folders in the New menu, in groups: the data, the observations, the models, and the pieces
// that combine them
const MADE: ScreenFolder[][] = [
  ['datasets'],
  ['observations', 'psfs', 'lsfs', 'noise'],
  ['galaxies', 'lenses'],
  ['setups', 'fitters', 'comparisons'],
];

// The first options of a new piece, by its folder. Undefined stands for the template of the folder
// in the library, which is written for editing by hand.
//
// A galaxy, a comparison and a fit start empty, and the user adds parts to them in their sheets. An
// observation starts as that of a cube, and the user can change its kind. A fit starts on the
// device of the last fit.
type Start = (defs: Defs | undefined, driver: Options | null) => Options | undefined;

const fromTemplate: Start = () => undefined;

const STARTS: Record<Exclude<ScreenFolder, 'datasets'>, Start> = {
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
      label: PIECE_KINDS[folder].one,
      icon: PIECE_ICONS[folder],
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

// The new piece that the dialog is about. `failed` says why it could not be made.
const newPiece = createStore<{ folder: ScreenFolder; failed?: string } | null>(null);

// Make a new piece and open its screen, where the user types its name. If the piece cannot be made,
// a dialog says why.
//
// options: The options of the piece; by default those of STARTS.
// like: A name to start from, by default the kind of the piece. A number is added if the name is
// taken.
// takesEdits: Whether the options contain the edits of the present screen. The screen is then left
// without a question about unsaved edits.
export function useMake() {
  // No project is open while Go to is used to open one.
  const { project } = usePageLocation();
  const index = useProject(project).data;
  const { mutateAsync: create } = useCreatePiece(project ?? '');
  const devices = useDevices().data ?? [];
  const last = useLastFitDriver();
  const driver = last !== null && deviceOf(devices, last) ? last : null;
  const defs = useDefs();
  return useCallback(
    (
      folder: keyof typeof STARTS,
      options?: Options,
      like = PIECE_KINDS[folder].one.toLowerCase(),
      takesEdits = false,
    ) => {
      const make = async () => {
        const name = freeName(pieceNameOf(like), takenNames(index, folder));
        try {
          await create({ folder, name, content: options ?? STARTS[folder](defs, driver) });
        } catch (error) {
          newPiece.set({ folder, failed: error instanceof Error ? error.message : String(error) });
          return;
        }
        openNew({ folder, name });
      };
      leaveThen(() => void make(), takesEdits);
    },
    [index, create, driver, defs],
  );
}

// Start a new piece of a folder. A dataset opens its own screen. Any other piece is made at once.
export function useStart() {
  const make = useMake();
  const older = useOlder();
  return useCallback(
    (folder: ScreenFolder) => {
      if (folder === 'datasets') go({ kind: 'new-dataset' });
      else if (older) newPiece.set({ folder });
      else make(folder);
    },
    [make, older],
  );
}

// The dialog about a new piece: why it could not be made, or, in a project of an older GBKFIT, the
// question whether to update the project first
export function NewPieceDialog({ project }: { project: string }) {
  const asked = useStore(newPiece);
  const older = useOlder();
  const close = () => newPiece.set(null);
  if (asked === null) return null;
  if (older) return <UpdateDialog project={project} onClose={close} />;
  return (
    <Dialog title={`No new ${inSentence(PIECE_KINDS[asked.folder].one)}`} onClose={close}>
      <Failure>{asked.failed}</Failure>
    </Dialog>
  );
}
