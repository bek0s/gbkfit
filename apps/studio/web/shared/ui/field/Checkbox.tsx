import { Checkbox as MantineCheckbox } from '@mantine/core';
import styles from './Checkbox.module.css';

// A box to switch something on or off, with a label
export function Checkbox({
  label,
  title,
  checked,
  disabled,
  onChange,
}: {
  label: string;
  title?: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <MantineCheckbox
      size="xs"
      classNames={{ label: styles.label }}
      wrapperProps={{ 'data-part': 'checkbox' }}
      label={label}
      title={title}
      checked={checked}
      disabled={disabled}
      onChange={(event) => onChange(event.currentTarget.checked)}
    />
  );
}
