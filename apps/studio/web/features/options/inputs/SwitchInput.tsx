import { ChoiceBox } from '@/shared/ui/field/Select';
import type { InputProps } from '../option';

const STATES = [
  { isOn: false, title: 'Off' },
  { isOn: true, title: 'On' },
];

// The input of an option that is on or off. Without a value and a default, it is off.
export function SwitchInput({
  option: { title, about, fallback, source },
  value,
  onChange,
}: Omit<InputProps<'switch'>, 'reading'>) {
  const isGiven = typeof value === 'boolean';
  const byDefault = fallback === true;
  const isOn = isGiven ? value : byDefault;
  return (
    <ChoiceBox
      label={title}
      text={<span data-default={!isGiven || undefined}>{source ?? (isOn ? 'On' : 'Off')}</span>}
      title={about}
      entries={STATES.map((state) => ({
        label: state.title,
        current: state.isOn === isOn,
        onClick: () => onChange(state.isOn === byDefault ? undefined : state.isOn),
      }))}
    />
  );
}
