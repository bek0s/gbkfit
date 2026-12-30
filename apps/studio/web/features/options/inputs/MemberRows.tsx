import type { ReactNode } from 'react';
import { retyped } from '@/entities/library/newItems';
import { typesOf } from '@/entities/library/schema';
import { isObject } from '@/shared/lib/options';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { RowGroup } from '@/shared/ui/sheet/Row';
import { useOptionsScope } from '../context';
import type { HasRows, InputProps, Option } from '../option';
import { OptionLine } from '../OptionLine';
import type { Choice } from '../reading';
import { ListItemRows, RemoveItem } from './ListItemRows';
import { MemberForm } from './MemberForm';

// The rows of a member of a family, e.g. a weight function: the menu of its type, which also has
// the choices that are not types, and its options (see MemberForm)
export const MemberRows = ({
  reading: { family, choices },
  ...rest
}: InputProps<'member'> & HasRows) => <Member family={family} choices={choices} {...rest} />;

// The rows of a list of members
export function MembersRows({
  reading: { family },
  Rows,
  ...list
}: InputProps<'members'> & HasRows) {
  const { defs } = useOptionsScope();
  const [first] = typesOf(defs, family);
  return (
    <ListItemRows {...list} start={() => retyped(defs, family, {}, first.value)}>
      {({ onRemove, ...item }) => (
        <Member
          family={family}
          Rows={Rows}
          end={<RemoveItem label={item.option.problemLabel} onClick={onRemove} />}
          {...item}
        />
      )}
    </ListItemRows>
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
  // Shown at the end of the row of the type, e.g. the button that removes the member from its list
  end?: ReactNode;
}) {
  const { defs } = useOptionsScope();
  const { path, problemLabel, about, isRequired } = option;
  const types = typesOf(defs, family);
  const own = isObject(value) ? value : null;
  const chosen = choices.find((choice) => choice.value === value);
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
      {own && (
        <RowGroup>
          <MemberForm family={family} value={own} onChange={onChange} path={path} Rows={Rows} />
        </RowGroup>
      )}
    </OptionLine>
  );
}
