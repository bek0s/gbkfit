import { ChoiceBox } from './Select';

// A choice between on and off that looks like the other choices in the rows of a sheet.
// `description` says what "on" gives.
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
