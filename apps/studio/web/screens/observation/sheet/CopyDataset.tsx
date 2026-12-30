import { Caret } from '@/shared/ui/icons/signs';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Menu } from '@/shared/ui/overlay/Menu';
import styles from './CopyDataset.module.css';

export interface NamedDataset {
  name: string;
  // The title of the kind of the dataset
  kind: string;
}

// The menu that copies the kind, the sampling and the beam of a dataset to the observation. Another
// entry removes the options of the sampling, so that the library uses its defaults.
export function CopyDataset({
  datasets,
  onCopy,
  onClear,
}: {
  datasets: NamedDataset[];
  onCopy: (name: string) => void;
  onClear: () => void;
}) {
  const entries: MenuEntry[] =
    datasets.length > 0
      ? [
          { section: 'Datasets' },
          ...datasets.map(({ name, kind }) => ({
            label: name,
            description: kind,
            onClick: () => onCopy(name),
          })),
        ]
      : [{ label: 'No datasets yet', onClick: () => {}, disabled: true }];
  return (
    <Menu
      label="Copy a dataset"
      side="end"
      width={260}
      entries={[
        ...entries,
        { line: true },
        {
          label: 'By default',
          description: 'Removes its sampling options',
          onClick: onClear,
        },
      ]}
      target={
        <button
          type="button"
          className={styles.copy}
          title="Copy the kind, sampling and beam of a dataset"
        >
          Copy from
          <Caret />
        </button>
      }
    />
  );
}
