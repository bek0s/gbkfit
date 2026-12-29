import type { ReactNode } from 'react';
import { when } from '@/shared/lib/format';
import { ItemRemoveButton } from '@/shared/ui/button/RemoveButton';
import styles from './RecentLine.module.css';

// A line of a list of what was opened last, or of what leads to the others
export const RecentLine = ({
  icon,
  name,
  at,
  onOpen,
  onRemove,
}: {
  icon?: ReactNode;
  name: string;
  // When it was opened
  at?: string;
  onOpen: () => void;
  // Takes it off the list, at the end of its line while the mouse is on it
  onRemove?: () => void;
}) => (
  <div className={styles.line} data-removable={onRemove !== undefined || undefined}>
    <button type="button" className={styles.open} onClick={onOpen}>
      {icon}
      <b className={styles.name}>{name}</b>
      {at && <small className={styles.when}>{when(at)}</small>}
    </button>
    {onRemove && (
      <ItemRemoveButton className={styles.remove} label="Remove from Recent" onClick={onRemove} />
    )}
  </div>
);
