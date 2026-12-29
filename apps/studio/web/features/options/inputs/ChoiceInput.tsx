import { ChoiceBox } from '@/shared/ui/field/Select';
import type { InputProps } from '../option';

// One of a few values: a menu, in which its default says that it is one. Another value
// shows as it is saved, marked.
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
  // While none is given, the default among the choices is the one marked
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
