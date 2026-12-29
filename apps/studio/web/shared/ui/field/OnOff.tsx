import { ChoiceBox } from './Select';

// Whether something is there or not, in the box of a row, as a choice beside
// others is: with what it is when it is there
export function OnOff({
  label,
  title,
  description,
  on,
  onChange,
}: {
  label: string;
  title?: string;
  description?: string;
  on: boolean;
  onChange: (on: boolean) => void;
}) {
  return (
    <ChoiceBox
      label={label}
      text={on ? 'On' : 'Off'}
      title={title}
      faint={!on}
      entries={[
        { label: 'Off', current: !on, onClick: () => on && onChange(false) },
        { label: 'On', description, current: on, onClick: () => !on && onChange(true) },
      ]}
    />
  );
}
