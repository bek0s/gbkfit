// An option of a piece as a row of its sheet, of what the library's schema says
// it is: one part of inputs/ for each kind. An option set to its default is left
// out of the configuration.
import type { ReactNode } from 'react';
import { propertiesOf, resolveRef, type Schema } from '@/entities/library/schema';
import { isObject, withKey, type Path } from '@/shared/lib/options';
import { useOptionsScope } from './context';
import { AxesInput } from './inputs/AxesInput';
import { ChoiceInput } from './inputs/ChoiceInput';
import { ChoiceOrNumbersRow } from './inputs/ChoiceOrNumbersRow';
import { FileInput } from './inputs/FileInput';
import { GroupRows, GroupsRows } from './inputs/GroupRows';
import { KeptValue } from './inputs/KeptValue';
import { MeasureInput } from './inputs/MeasureInput';
import { MemberForm, type MemberProps } from './inputs/MemberForm';
import { MemberRows, MembersRows } from './inputs/MemberRows';
import { NamesInput } from './inputs/NamesInput';
import { NumberOption } from './inputs/NumberOption';
import { NumbersInput } from './inputs/NumbersInput';
import { PieceInput } from './inputs/PieceInput';
import { QuantityRow } from './inputs/QuantityRow';
import { ReferenceMenu } from './inputs/ReferenceMenu';
import { SwitchInput } from './inputs/SwitchInput';
import { TextOption } from './inputs/TextOption';
import { optionOf, type RowsProps } from './option';
import { OptionLine } from './OptionLine';
import { readingOf } from './reading';
import { sliderOf } from './sliders';

export function OptionRow({
  name,
  node,
  value,
  onChange,
  path,
  names,
  ...said
}: {
  name: string;
  // What its schema says of it
  node: Schema;
  // (undefined: not given)
  value: unknown;
  onChange: (value: unknown) => void;
  path: Path;
  // Its title, if not that of its schema, and what is under it
  title?: string;
  note?: ReactNode;
  // What names it among the problems, if not its title
  problemLabel?: string;
  // Of names: what none of them means, and those there are to choose from
  names?: { none: string; known?: string[] };
}) {
  const { defs, fromData, hasSliders } = useOptionsScope();
  const reading = readingOf(node, value, defs);
  const option = optionOf({ name, node, value, path, reading, fromData, ...said });
  const given = { value, onChange };
  const set = { option, ...given };
  switch (reading.kind) {
    case 'choice':
      return <OptionLine option={option} control={<ChoiceInput {...set} reading={reading} />} />;
    case 'switch':
      return <OptionLine option={option} control={<SwitchInput {...set} />} />;
    case 'number': {
      const slider = hasSliders ? sliderOf(name, node, reading.takes[0]) : null;
      return (
        <OptionLine
          option={option}
          control={<NumberOption {...set} reading={reading} slider={slider} />}
        />
      );
    }
    case 'axes':
      return <OptionLine option={option} control={<AxesInput {...set} reading={reading} />} />;
    case 'numbers':
      return <OptionLine option={option} control={<NumbersInput {...set} reading={reading} />} />;
    case 'choiceOrNumbers':
      return <ChoiceOrNumbersRow {...set} reading={reading} />;
    case 'quantity':
      return <QuantityRow {...set} reading={reading} />;
    case 'measure':
      return <OptionLine option={option} control={<MeasureInput {...set} />} />;
    case 'text':
      return <OptionLine option={option} control={<TextOption {...set} />} />;
    case 'file':
      return <OptionLine option={option} control={<FileInput {...given} />} />;
    case 'names':
      return <OptionLine option={option} control={<NamesInput {...set} {...names} />} />;
    case 'references':
      return (
        <OptionLine
          option={option}
          control={<ReferenceMenu {...set} {...names} reading={reading} />}
        />
      );
    case 'group': {
      const [only, ...others] = Object.keys(propertiesOf(reading.node));
      if (others.length > 0) return <GroupRows {...set} reading={reading} Rows={OptionRows} />;
      // A group of one option is that option, by the title of the group, e.g. a UV
      // coverage by its file
      const own = isObject(value) ? value : {};
      return (
        <OptionRow
          name={only}
          node={propertiesOf(reading.node)[only]}
          value={own[only]}
          onChange={(next) => onChange(next === undefined ? undefined : { ...own, [only]: next })}
          path={[...path, only]}
          title={option.title}
          note={option.note}
          problemLabel={option.problemLabel}
        />
      );
    }
    case 'groups':
      return <GroupsRows {...set} reading={reading} Rows={OptionRows} />;
    case 'member':
      return <MemberRows {...set} reading={reading} Rows={OptionRows} />;
    case 'members':
      return <MembersRows {...set} reading={reading} Rows={OptionRows} />;
    case 'piece':
      return <OptionLine option={option} control={<PieceInput {...given} reading={reading} />} />;
    case 'kept':
      return <OptionLine option={option} control={<KeptValue {...given} />} />;
  }
}

// Options of an object, a row each, those of the keys given or all of its schema
export function OptionRows({ node, keys, value, onChange, path }: RowsProps) {
  const properties = propertiesOf(resolveRef(node, useOptionsScope().defs));
  return (keys ?? Object.keys(properties).filter((key) => key !== 'type'))
    .filter((key) => key in properties)
    .map((key) => (
      <OptionRow
        key={key}
        name={key}
        node={properties[key]}
        value={value[key]}
        path={[...path, key]}
        onChange={(next) => onChange(withKey(value, key, next))}
      />
    ));
}

// The options of a member of a family that has a sheet or a section of its own
export const MemberOptions = (props: MemberProps) => <MemberForm {...props} Rows={OptionRows} />;
