import { ringsOf } from '@/entities/galaxy/components';
import { withKey } from '@/entities/library/schema';
import { shortName } from '@/entities/parameter/owners';
import type { Param } from '@/entities/parameter/param';
import { settingOf, withValues } from '@/entities/parameter/setting';
import { SettingRow } from '@/features/parameters/SettingRow';
import { useGalaxySheet } from './context';
import { ValuesRow } from './ValuesRow';

// A parameter of a galaxy as a row of its sheet, in the model and in the list of
// the parameters: several values, e.g. one per ring, as ValuesRow says, and else as
// SettingRow does. Whether a fit frees it, and its limits then, are set in the fit;
// those that its params block gives are kept as its value changes.
export function ParamLine({
  param,
  limit = Infinity,
  open,
  onOpen,
  current,
}: {
  param: Param;
  // The most that its lengths reach, e.g. those of the height of a trait
  limit?: number;
  // Whether its values are open, if it has several
  open: boolean;
  onOpen: () => void;
  // Whether the keys of its list act on it
  current?: boolean;
}) {
  const { draft, options, params, properties, ...sheet } = useGalaxySheet();
  const setting = settingOf(properties, param);
  const set = (next: unknown) =>
    draft.edit(({ properties }) => ({ properties: withKey(properties, param.name, next) }));
  const row = {
    param,
    title: param.title ?? shortName(param, options, params),
    field: Math.min(sheet.field, limit),
    current,
  };
  if ('values' in setting && param.size !== 1)
    return (
      <ValuesRow
        {...row}
        values={setting.values}
        rings={ringsOf(options, param.owner)}
        open={open}
        onOpen={onOpen}
        onValues={(values) => set(withValues(properties[param.name], param, values))}
        onText={set}
      />
    );
  return <SettingRow {...row} params={params} properties={properties} onSet={set} />;
}
