import { significant } from '@/shared/lib/format';
import { InputBox, TextLines } from './Box';
import { savedText } from './saved';
import { useTyped } from './useTyped';

// A list of numbers, typed (see useTyped), e.g. '2 × 2 × 1'; or, settled, set only as it
// is left (of one whose every change costs, e.g. the radii of the rings, which resample
// the values of each). `none` is what no numbers read as. What of it is no number shows as
// it is saved, marked.
export function ListInput({
  value,
  label,
  none = 'none',
  valid,
  least = 0,
  settled = false,
  lines = 1,
  onChange,
}: {
  value: unknown;
  label: string;
  none?: string;
  valid: (value: number) => boolean;
  // The fewest numbers that it can have; 0: it can be cleared
  least?: number;
  settled?: boolean;
  // Those of its box
  lines?: number;
  onChange: (value: unknown) => void;
}) {
  // One alone, or several; none given, none
  const items: unknown[] = [value ?? []].flat();
  const isUnread = items.some((item) => typeof item !== 'number');
  const { text, isTyping, isWrong, why, props } = useTyped<HTMLInputElement & HTMLTextAreaElement>({
    value,
    whole: items.map(savedText).join(', '),
    label,
    waits: settled || isUnread,
    refusal: (typed) => {
      if (typed === '') return null;
      const numbers = numbersOf(typed);
      if (numbers.length === 0 || numbers.some(Number.isNaN)) return 'Not a list of numbers';
      if (numbers.length < least) return `It needs ${least} numbers`;
      return numbers.every(valid) ? null : 'It cannot have one of them';
    },
    set: (typed) => {
      if (typed === '' && least > 0) return false;
      onChange(typed === '' ? undefined : numbersOf(typed));
      return true;
    },
    putBack: (before) => before !== value && onChange(before),
  });
  const box = {
    ...props,
    'aria-label': label,
    value: text ?? items.map(itemText).join(', '),
    placeholder: none,
    invalid: isWrong || (isUnread && !isTyping),
    title: why ?? undefined,
  };
  return lines > 1 ? <TextLines {...box} rows={lines} spellCheck={false} /> : <InputBox {...box} />;
}

const numbersOf = (text: string): number[] =>
  text
    .split(/\s*(?:[×x*,]|\s)\s*/i)
    .filter(Boolean)
    .map(Number);

const itemText = (item: unknown) =>
  typeof item === 'number' ? significant(item, 6) : savedText(item);
