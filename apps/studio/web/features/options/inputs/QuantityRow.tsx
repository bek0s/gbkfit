import { NumberInput } from '@/shared/ui/field/NumberInput';
import { UnitMenu } from '@/shared/ui/field/UnitMenu';
import { useQuantity } from '@/shared/ui/field/useQuantity';
import { useOptionsScope } from '../context';
import type { InputProps } from '../option';
import { OptionLine } from '../OptionLine';
import { SPEED, SPEEDS } from '../sliders';
import { NumberSlider } from './NumberSlider';

// The row of a number with a unit. The menu after the title chooses the unit. A velocity also has a
// slider, if the sheet has sliders.
export function QuantityRow({
  option,
  reading: { units },
  value,
  onChange,
}: InputProps<'quantity'>) {
  const { title, source, isRequired } = option;
  const text = typeof value === 'string' ? value : undefined;
  const { units: preferred, hasSliders } = useOptionsScope();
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
        <>
          <NumberInput
            value={number}
            label={title}
            placeholder={source ?? (isRequired ? 'required' : 'none')}
            wide={source !== undefined}
            onChange={setNumber}
            onClear={() => setNumber(undefined)}
          />
          {hasSliders && unit === SPEED && (
            <NumberSlider
              span={SPEEDS}
              label={title}
              value={typeof number === 'number' ? number : undefined}
              onChange={setNumber}
            />
          )}
        </>
      }
    />
  );
}
