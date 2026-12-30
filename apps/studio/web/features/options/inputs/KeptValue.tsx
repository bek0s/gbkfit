import { RemoveButton } from '@/shared/ui/button/RemoveButton';
import { Note } from '@/shared/ui/state/Note';
import type { InputProps } from '../option';
import styles from './KeptValue.module.css';

// A value that no row can edit, e.g. a table along the spectral axis. It is shown as text and can
// only be removed.
export function KeptValue({ value, onChange }: Pick<InputProps<'kept'>, 'value' | 'onChange'>) {
  if (value === undefined) return <Note inline>Edit it in the file</Note>;
  const text = JSON.stringify(value);
  return (
    <>
      <code className={styles.value} title={`Not edited here: ${text}`}>
        {text}
      </code>
      <RemoveButton label="Remove it" onClick={() => onChange(undefined)} />
    </>
  );
}
