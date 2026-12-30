import { ChoiceBox } from '@/shared/ui/field/Select';
import type { InputProps } from '../option';

// The menu of an option with a few values. The entry of the default says that it is the default. A
// saved value that is not in the menu is shown and marked.
export function ChoiceInput({
  option: { title, about, fallback, isRequired, source },
  reading: { choices },
  value,
  onChange,
}: InputProps<'choice'>) {
  const isGiven = value !== undefined && value !== null;
  const byDefault = choices.find((choice) => choice.value === fallback);
  const current = choices.find((choice) => choice.value === value);
  const text = isGiven
    ? (current?.title ?? String(value))
    : (source ?? byDefault?.title ?? 'By default');
  // Without a value, the entry of the default is marked, if the default is one of the choices.
  const offersNone = !isRequired && (isGiven || source !== undefined || byDefault === undefined);
  const marked = isGiven || source ? value : fallback;
  return (
    <ChoiceBox
      label={title}
      text={<span data-default={!(current || isGiven) || undefined}>{text}</span>}
      invalid={isGiven && !current}
      title={about}
      entries={[
        ...(offersNone
          ? [
              {
                label: source ?? (byDefault ? `By default (${byDefault.title})` : 'By default'),
                current: !isGiven,
                onClick: () => onChange(undefined),
              },
            ]
          : []),
        ...choices.map((choice) => ({
          label: choice.title,
          current: choice.value === marked,
          onClick: () => onChange(choice.value === fallback ? undefined : choice.value),
        })),
      ]}
    />
  );
}
