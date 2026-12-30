import { SegmentedControl } from '@mantine/core';
import type { SelectOption } from './Select';
import styles from './Segments.module.css';

const CLASSES = {
  root: styles.segments,
  indicator: styles.indicator,
  control: styles.control,
  label: styles.label,
};

// A choice among a few options that are all visible, side by side. The small size fits into a line
// of text. A disabled option can say in its tooltip why it is disabled.
export function Segments<T extends string>({
  label,
  value,
  options,
  onChange,
  onRepeat,
  size = 'control',
}: {
  label: string;
  value: T | null;
  options: readonly (SelectOption<T> & { title?: string })[];
  onChange: (value: T) => void;
  // Called when the user clicks the option that is already chosen
  onRepeat?: (value: T) => void;
  size?: 'control' | 'small';
}) {
  return (
    <SegmentedControl
      size="xs"
      classNames={CLASSES}
      aria-label={label}
      data-part="segments"
      data-small={size === 'small' || undefined}
      data={options.map(({ value: each, label: text, title, disabled }) => ({
        value: each,
        disabled,
        label: (
          <span className={styles.text} data-text={text} title={title}>
            {text}
          </span>
        ),
      }))}
      value={value ?? ''}
      onChange={(next) => onChange(next as T)}
      onClick={(event) => {
        const { target } = event;
        if (value !== null && target instanceof HTMLInputElement && target.value === value)
          onRepeat?.(value);
      }}
    />
  );
}
