import { Caret } from '@/shared/ui/icons/signs';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Menu } from '@/shared/ui/overlay/Menu';
import styles from './CopyDataset.module.css';

export interface NamedDataset {
  name: string;
  // The title of its kind
  kind: string;
}

// The menu that makes an observation like a dataset, of its kind, its sampling and its
// beam, or leaves its sampling to the library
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
