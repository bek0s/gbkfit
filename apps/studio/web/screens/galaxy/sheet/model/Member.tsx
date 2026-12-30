// Rows for the options of a galaxy that have a type, e.g. a trait, the profile of a halo or the
// gravity: a row for the type, one for each option of the type, and one for each parameter.
import type { ReactNode } from 'react';
import { unmoved } from '@/entities/galaxy/moves';
import { retyped } from '@/entities/library/newItems';
import { memberOf, typesOf } from '@/entities/library/schema';
import { ownedBy } from '@/entities/parameter/owners';
import type { MemberProps } from '@/features/options/inputs/MemberForm';
import { MemberOptions, OptionRows } from '@/features/options/OptionRow';
import { getAt, isObject, type Options, type Path } from '@/shared/lib/options';
import { Select } from '@/shared/ui/field/Select';
import { Row } from '@/shared/ui/sheet/Row';
import { useGalaxySheet } from '../context';
import { ParamRows } from './ParamRows';

// The row of a type. A new type keeps the options that it shares with the old one. Its other
// options start with the values of the library.
export function TypeRow({
  family,
  types,
  value,
  onChange,
  title,
  about,
  label = title,
  none,
  end,
}: {
  family: string;
  // The types to choose from; null for all types of the family
  types?: string[] | null;
  value: unknown;
  onChange: (value: Options | undefined) => void;
  title: string;
  about?: string;
  // The label of the menu; the title if not given
  label?: string;
  // The entry of the menu that leaves the option out; not given if the option is required
  none?: string;
  // What stands at the end of the row, e.g. a button that removes the trait
  end?: ReactNode;
}) {
  const { defs } = useGalaxySheet();
  return (
    <Row
      label={title}
      about={about}
      control={
        <>
          <Select
            label={label}
            value={isObject(value) && 'type' in value ? value.type : value}
            options={[
              ...(none === undefined ? [] : [{ value: null, label: none }]),
              ...typesOf(defs, family, types),
            ]}
            onChange={(type) =>
              onChange(type === null ? undefined : retyped(defs, family, value, type))
            }
          />
          {end}
        </>
      }
    />
  );
}

// The rows of the options and then of the parameters of a type; nothing if no type is given
export function PartMemberRows({
  family,
  path,
  limit,
  onChange,
  ...shown
}: {
  // The largest length that the sliders of the parameters reach
  limit?: number;
  // Called with the new value. Without it, the value is set at its path.
  onChange?: (value: Options) => void;
} & Pick<MemberProps, 'family' | 'path' | 'apart' | 'titles'>) {
  const { options, params, set } = useGalaxySheet();
  const value = getAt(options, path);
  if (!isObject(value)) return null;
  return (
    <>
      <MemberOptions
        family={family}
        path={path}
        value={value}
        onChange={onChange ?? ((next) => set(path, next, unmoved))}
        {...shown}
      />
      <ParamRows params={ownedBy(params, path)} limit={limit} />
    </>
  );
}

// The rows of options of a component, of a part of the mass or of the gravity: only `keys`, or all
// of them
export function PartOptions({
  family,
  path,
  keys,
}: {
  family: string;
  path: Path;
  keys?: string[];
}) {
  const { defs, options, set } = useGalaxySheet();
  const value = getAt(options, path);
  if (!isObject(value)) return null;
  return (
    <OptionRows
      node={memberOf(defs, family, value.type) ?? {}}
      keys={keys}
      path={path}
      value={value}
      onChange={(next) => set(path, next, unmoved)}
    />
  );
}
