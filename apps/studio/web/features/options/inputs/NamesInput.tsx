import { ChoiceBox } from '@/shared/ui/field/Select';
import { TextInput } from '@/shared/ui/field/TextInput';
import type { InputProps } from '../option';

// The input of a list of names. The user types the names, separated by commas or spaces. If the
// possible names are known, a menu turns each on or off.
//
// none: What the option means without names. By default this is 'all', or 'none' if the default of
// the option is an empty list.
export function NamesInput({
  option: { title, about, fallback },
  value,
  known,
  none = Array.isArray(fallback) ? 'none' : 'all',
  onChange,
}: Omit<InputProps<'names'>, 'reading'> & { known?: string[]; none?: string }) {
  const names = Array.isArray(value) ? value.map(String) : [];
  const set = (next: string[]) => onChange(next.length ? next : undefined);
  if (!known)
    return (
      <TextInput
        value={names.join(', ')}
        label={title}
        placeholder={none}
        onChange={(text) => set(text.split(/[\s,]+/).filter(Boolean))}
      />
    );
  return (
    <ChoiceBox
      label={title}
      text={<span data-default={!names.length || undefined}>{names.join(', ') || none}</span>}
      title={about}
      entries={[
        {
          label: none === 'all' ? 'All' : `All (${none})`,
          current: names.length === 0,
          onClick: () => set([]),
        },
        ...[...new Set([...known, ...names])].map((name) => ({
          label: name,
          current: names.includes(name),
          onClick: () =>
            set(names.includes(name) ? names.filter((each) => each !== name) : [...names, name]),
        })),
      ]}
    />
  );
}
