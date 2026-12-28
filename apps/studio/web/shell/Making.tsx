// Making things, from anywhere: the New menu of the bar, and the dialog
// that names a new block (or the flow of its own of a dataset or of an
// observation).
import { useState, type ComponentType } from 'react';
import { useCreateBlock, useDevices } from '../api/queries';
import { comparisonOf } from '../components/comparison';
import { deviceOf, useLastFitDriver } from '../components/devices';
import { inSentence } from '../components/format';
import { PlusIcon } from '../components/icons';
import { Button, Caret, TextField } from '../components/ui/basics';
import { Dialog, DropMenu, type MenuEntry } from '../components/ui/overlays';
import { useStudio } from '../studio';
import { BLOCK_ICONS } from './blockIcons';
import { DataKindDialog } from './DataKindDialog';
import { UpdateDialog, useOlder } from './Notices';
import { ObservationKindDialog } from './ObservationKindDialog';
import { kindOf } from './sections';

// How a new block of a folder is made: by its name, from the template of
// its folder (see NamingDialog), or by a flow of its own (a dataset by its
// kind of data, an observation by its kind)
export interface AdderProps {
  project: string;
  folder: string;
  onDone: () => void;
}

const ADDERS: Record<string, ComponentType<AdderProps>> = { datasets: DataKindDialog, observations: ObservationKindDialog };

// The folders of the new blocks the menu makes: the data, how they are
// seen, the models, and what puts them together
const MADE = [['datasets'], ['observations', 'psfs', 'lsfs', 'noise'], ['galaxies', 'lenses'], ['setups', 'fitters', 'comparisons']];

export function NewMenu() {
  const { startAdding } = useStudio();
  const entries: MenuEntry[] = MADE.flatMap((folders, i) => [
    ...(i > 0 ? [{ line: true as const }] : []),
    ...folders.map((folder) => ({ label: kindOf(folder), icon: BLOCK_ICONS[folder], onClick: () => startAdding(folder) })),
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

// The dialog of the block being made (see Studio.adding): its own flow for
// a dataset, its name for the others; in a project made with an older
// GBKFIT, what updates it first
export function Adding() {
  const { project, adding, startAdding } = useStudio();
  const older = useOlder();
  if (project === null || adding === null) return null;
  if (older) return <UpdateDialog project={project} onClose={() => startAdding(null)} />;
  const Adder = ADDERS[adding] ?? NamingDialog;
  return <Adder project={project} folder={adding} onDone={() => startAdding(null)} />;
}

// What a new block of a folder starts with, where it is not the template
// of its folder (see the library's project templates, made to be edited
// by hand): a galaxy starts empty, its components and its mass added in
// its sheet; a comparison (of the Studio: it has no template) compares
// nothing yet; a fit, nothing yet, its pieces added in its sheet (it runs
// where the last one was chosen to, see DeviceMenu)
const STARTS: Record<string, Record<string, unknown>> = { galaxies: {}, comparisons: comparisonOf([]), setups: { galaxies: [], observations: [] } };

function NamingDialog({ project, folder, onDone }: AdderProps) {
  const { go } = useStudio();
  const create = useCreateBlock(project);
  const [name, setName] = useState('');
  const kind = inSentence(kindOf(folder));
  const devices = useDevices().data ?? [];
  const driver = useLastFitDriver();
  const start = folder === 'setups' && driver !== null && deviceOf(devices, driver) ? { ...STARTS.setups, driver } : STARTS[folder];
  const submit = () =>
    name.trim() &&
    create.mutate(
      { folder, name: name.trim(), content: start },
      {
        onSuccess: () => {
          onDone();
          go({ kind: 'block', folder, name: name.trim() });
        },
      },
    );
  return (
    <Dialog title={`New ${kind}`} onClose={onDone}>
      <div className="naming">
        <TextField
          autoFocus
          mono
          value={name}
          placeholder="Name"
          label={`The name of the new ${kind}`}
          onChange={setName}
          onKeyDown={(event) => {
            if (event.key === 'Enter') submit();
          }}
        />
        {create.error && <p className="error">{create.error.message}</p>}
        <div className="naming-actions">
          <Button onClick={onDone}>Cancel</Button>
          <Button kind="primary" disabled={!name.trim() || create.isPending} onClick={submit}>
            Create
          </Button>
        </div>
      </div>
    </Dialog>
  );
}
