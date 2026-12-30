import { useState } from 'react';
import { IconButton } from '@/shared/ui/button/IconButton';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { Caret } from '@/shared/ui/icons/signs';
import { Menu } from '@/shared/ui/overlay/Menu';
import type { InputProps } from '../option';
import { OptionLine } from '../OptionLine';
import { AxesInput } from './AxesInput';
import { NumberOption } from './NumberOption';
import { NumbersInput } from './NumbersInput';

// The row of an option that is a choice or numbers, e.g. an extent that can be 'spans the galaxies'
// or a length. A choice is shown as a menu. Numbers are shown in boxes, with the menu beside them.
export function ChoiceOrNumbersRow({
  option,
  reading: { choices, numbers },
  value,
  onChange,
}: InputProps<'choiceOrNumbers'>) {
  const { title, about, fallback, isRequired } = option;
  const isNumbers = typeof value === 'number' || Array.isArray(value);
  const isGiven = value !== undefined && value !== null;
  // The user chose 'A value of its own', but has not typed a number yet. `of` is the choice before
  // that. The state ends if another choice is made, e.g. by an undo.
  const [asked, setAsked] = useState<{ of: unknown } | null>(null);
  const isAnother = isGiven && !isNumbers && value !== asked?.of;
  const isOwn = isNumbers || (asked !== null && !isAnother);
  const current = choices.find((choice) => choice.value === (value ?? fallback));
  const pick = (next: unknown) => {
    setAsked(null);
    onChange(next);
  };
  const hasDefault = choices.some((choice) => choice.value === fallback);
  const entries = [
    ...(hasDefault || isRequired
      ? []
      : [{ label: 'By default', current: !isOwn && !current, onClick: () => pick(undefined) }]),
    ...choices.map((choice) => ({
      label: choice.title,
      current: !isOwn && choice === current,
      onClick: () => pick(choice.value === fallback ? undefined : choice.value),
    })),
    { label: 'A value of its own', current: isOwn, onClick: () => setAsked({ of: value }) },
  ];
  if (!isOwn)
    return (
      <OptionLine
        option={option}
        unit={null}
        control={
          <ChoiceBox
            label={title}
            text={
              <span data-default={!isGiven || undefined}>{current?.title ?? 'By default'}</span>
            }
            title={about}
            entries={entries}
          />
        }
      />
    );
  // The default is a choice, so the boxes of the numbers do not show it.
  const set = { option: { ...option, fallback: undefined }, value, onChange };
  return (
    <OptionLine
      option={option}
      control={
        <>
          {numbers.kind === 'number' && <NumberOption {...set} reading={numbers} />}
          {numbers.kind === 'axes' && <AxesInput {...set} reading={numbers} />}
          {numbers.kind === 'numbers' && <NumbersInput {...set} reading={numbers} />}
          <Menu
            label={`Its ${title.toLowerCase()}: a choice, or a value of its own`}
            width={260}
            entries={entries}
            target={
              <IconButton size="row" label="A choice, or a value of its own">
                <Caret />
              </IconButton>
            }
          />
        </>
      }
    />
  );
}
