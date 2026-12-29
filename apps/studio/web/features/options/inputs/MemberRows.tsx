import type { ReactNode } from 'react';
import { formsOf, isObject, retyped, typesOf } from '@/entities/library/schema';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { RowGroup } from '@/shared/ui/sheet/Row';
import { useOptionsScope } from '../context';
import type { HasRows, InputProps, Option } from '../option';
import { OptionLine } from '../OptionLine';
import type { Choice } from '../reading';
import { ItemRows, RemoveItem } from './ItemRows';

// A member of a family, e.g. a weight function: its type, a menu, with the
// choices beside the types, and its options, a row each under it
export const MemberRows = ({
  reading: { family, choices },
  ...rest
}: InputProps<'member'> & HasRows) => <Member family={family} choices={choices} {...rest} />;

// A list of members
export function MembersRows({
  reading: { family },
  Rows,
  ...list
}: InputProps<'members'> & HasRows) {
  const { defs } = useOptionsScope();
  const [first] = typesOf(defs, family);
  return (
    <ItemRows {...list} start={() => retyped(defs, family, {}, first.value)}>
      {({ onRemove, ...item }) => (
        <Member
          family={family}
          Rows={Rows}
          end={<RemoveItem label={item.option.problemLabel} onClick={onRemove} />}
          {...item}
        />
      )}
    </ItemRows>
  );
}

function Member({
  family,
  choices = [],
  option,
  value,
  onChange,
  end,
  Rows,
}: HasRows & {
  family: string;
  choices?: Choice[];
  option: Option;
  value: unknown;
  onChange: (value: unknown) => void;
  // At the end of its row, e.g. what removes it from its list
  end?: ReactNode;
}) {
  const { defs } = useOptionsScope();
  const { path, problemLabel, about, isRequired } = option;
  const types = typesOf(defs, family);
  const own = isObject(value) ? value : null;
  const chosen = choices.find((choice) => choice.value === value);
  const form = own && formsOf(defs, family, own).form;
  const text = own
    ? (types.find((type) => type.value === own.type)?.label ?? String(own.type ?? ''))
    : (chosen?.title ?? 'None');
  return (
    <OptionLine
      option={option}
      control={
        <>
          <ChoiceBox
            label={problemLabel}
            text={<span data-default={own || chosen ? undefined : true}>{text}</span>}
            title={about}
            entries={[
              ...(isRequired
                ? []
                : [
                    { label: 'None', current: !own && !chosen, onClick: () => onChange(undefined) },
                  ]),
              ...choices.map((choice) => ({
                label: choice.title,
                current: choice === chosen,
                onClick: () => onChange(choice.value),
              })),
              ...types.map((type) => ({
                label: type.label,
                description: type.description,
                current: own?.type === type.value,
                onClick: () => onChange(retyped(defs, family, own ?? {}, type.value)),
              })),
            ]}
          />
          {end}
        </>
      }
    >
      {own && form && (
        <RowGroup>
          <Rows
            node={form}
            value={own}
            path={path}
            onChange={(next) => onChange({ ...next, type: own.type })}
          />
        </RowGroup>
      )}
    </OptionLine>
  );
}
