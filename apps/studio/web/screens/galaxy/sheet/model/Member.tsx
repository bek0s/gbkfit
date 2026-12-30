// What of a galaxy is a member of a family, e.g. a trait, the profile of a halo or
// the gravity: its type, its options and its parameters, a row each.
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

// Its type, a menu of those that it can be of. Another type keeps the options that
// it has too, and starts the others as the library does.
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
  // Null: every type of the family
  types?: string[] | null;
  value: unknown;
  onChange: (value: Options | undefined) => void;
  title: string;
  about?: string;
  // Of its menu
  label?: string;
  // What it is while it is not given, if it need not be
  none?: string;
  // At the end of the row, e.g. what removes it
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

// What its type takes, the options first (nothing, while it is not given)
export function PartMemberRows({
  family,
  path,
  limit,
  onChange,
  ...shown
}: {
  // The most that the lengths of its parameters reach
  limit?: number;
  // If it is not set by its path alone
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

// Options of a piece, or of the gravity, a row each: those of the keys given, or all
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
