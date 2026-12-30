import { SegmentedControl } from '@mantine/core';
import type { SelectOption } from './Select';
import styles from './Segments.module.css';

const CLASSES = {
  root: styles.segments,
  indicator: styles.indicator,
  control: styles.control,
  label: styles.label,
};

// One of a few choices, all seen, side by side: small, in a line of text. A
// choice that is disabled can say why as it is hovered.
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
  // What a click on the one chosen does, e.g. lays a preset out anew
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
