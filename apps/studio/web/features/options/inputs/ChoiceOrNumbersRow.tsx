import { useEffect, useState } from 'react';
import { IconButton } from '@/shared/ui/button/IconButton';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { Caret } from '@/shared/ui/icons/signs';
import { Menu } from '@/shared/ui/overlay/Menu';
import type { InputProps } from '../option';
import { OptionLine } from '../OptionLine';
import { AxesInput } from './AxesInput';
import { NumberOption } from './NumberOption';
import { NumbersInput } from './NumbersInput';

// One of a few choices, or numbers of its own, e.g. an extent that spans the
// galaxies: a menu while it is a choice, and the boxes of its numbers, with the
// menu beside them, while it is not
export function ChoiceOrNumbersRow({
  option,
  reading: { choices, numbers },
  value,
  onChange,
}: InputProps<'choiceOrNumbers'>) {
  const { title, about, fallback, isRequired } = option;
  const isNumbers = typeof value === 'number' || Array.isArray(value);
  // Whether numbers are asked for, before one is typed
  const [isAsked, setAsked] = useState(false);
  useEffect(() => {
    if (!isNumbers && value !== undefined && value !== null) setAsked(false);
  }, [isNumbers, value]);
  const isOwn = isNumbers || isAsked;
  const isGiven = value !== undefined && value !== null;
  const current = choices.find((choice) => choice.value === (value ?? fallback));
  const pick = (next: unknown) => {
    setAsked(false);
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
    { label: 'A value of its own', current: isOwn, onClick: () => setAsked(true) },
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
  // The default is a choice, which no box of a number says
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
