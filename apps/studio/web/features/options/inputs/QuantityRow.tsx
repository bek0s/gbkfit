import { NumberInput } from '@/shared/ui/field/NumberInput';
import { UnitMenu } from '@/shared/ui/field/UnitMenu';
import { useQuantity } from '@/shared/ui/field/useQuantity';
import { useOptionsScope } from '../context';
import type { InputProps } from '../option';
import { OptionLine } from '../OptionLine';

// A quantity: its number in the box, and its unit, a menu after the title
export function QuantityRow({
  option,
  reading: { units },
  value,
  onChange,
}: InputProps<'quantity'>) {
  const { title, source } = option;
  const text = typeof value === 'string' ? value : undefined;
  const { units: preferred } = useOptionsScope();
  const { number, unit, setNumber, setUnit } = useQuantity(text, units, onChange, preferred);
  return (
    <OptionLine
      option={option}
      unit={
        <UnitMenu
          label={`The unit of ${title.toLowerCase()}`}
          unit={unit}
          kinds={units}
          onChange={setUnit}
        />
      }
      control={
        <NumberInput
          value={number}
          label={title}
          placeholder={source ?? 'none'}
          valid={Number.isFinite}
          wide={source !== undefined}
          onChange={setNumber}
          onClear={() => setNumber(undefined)}
        />
      }
    />
  );
}
