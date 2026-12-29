import { isObject } from '@/entities/library/schema';
import { ListInput } from '@/shared/ui/field/ListInput';
import { TextInput } from '@/shared/ui/field/TextInput';
import type { InputProps } from '../option';
import styles from './MeasureInput.module.css';

// A value, or values, and any unit, e.g. the radii of profiles
export function MeasureInput({
  option: { title },
  value,
  onChange,
}: Omit<InputProps<'measure'>, 'reading'>) {
  const given = isObject(value) ? value : {};
  const unit = typeof given.unit === 'string' ? given.unit : '';
  const set = (value: unknown, unit: string) => {
    const next = {
      ...(value === undefined ? {} : { value }),
      ...(unit === '' ? {} : { unit }),
    };
    onChange(Object.keys(next).length ? next : undefined);
  };
  return (
    <span className={styles.measure}>
      <ListInput
        value={given.value}
        label={title}
        valid={Number.isFinite}
        onChange={(next) => set(next, unit)}
      />
      <TextInput
        value={unit}
        label={`The unit of ${title.toLowerCase()}`}
        placeholder="unit"
        narrow
        onChange={(next) => set(given.value, next)}
      />
    </span>
  );
}
