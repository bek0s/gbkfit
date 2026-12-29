import { ChoiceBox } from '@/shared/ui/field/Select';
import { useOptionsScope } from '../context';
import type { InputProps } from '../option';

// The names of parts of the piece or of blocks of the project that an option
// gives, one or several: a menu of those there are, each chosen, or in or out. A
// name given that is not among them stays in it, as missing. `none` is what none
// of them means.
export function ReferenceMenu({
  option: { title, isRequired },
  reading: { to, takesOne, takesSeveral },
  value,
  none = 'None',
  onChange,
}: InputProps<'references'> & { none?: string }) {
  const { parts, blocks } = useOptionsScope();
  const names = parts?.[to] ?? blocks[to] ?? [];
  const chosen = [value].flat().filter((name): name is string => typeof name === 'string');
  const set = (next: string[]) =>
    onChange(next.length === 0 ? undefined : takesOne && next.length === 1 ? next[0] : next);
  const toggled = (name: string) =>
    chosen.includes(name) ? chosen.filter((each) => each !== name) : [...chosen, name];
  const canBeNone = takesSeveral || !isRequired;
  const text = chosen.length ? chosen.join(', ') : canBeNone ? none : 'None';
  return (
    <ChoiceBox
      label={title}
      text={<span data-default={chosen.length === 0 || undefined}>{text}</span>}
      title={text}
      entries={[
        ...(canBeNone
          ? [{ label: none, current: chosen.length === 0, onClick: () => set([]) }]
          : []),
        ...[...new Set([...names, ...chosen])].map((name) => ({
          label: names.includes(name) ? name : `${name} (missing)`,
          current: chosen.includes(name),
          onClick: () => set(takesSeveral ? toggled(name) : [name]),
        })),
        ...(names.length === 0 && chosen.length === 0
          ? [
              {
                label: parts?.[to] ? 'None to name' : `The project has no ${to}`,
                onClick: () => {},
                disabled: true,
              },
            ]
          : []),
      ]}
    />
  );
}
