import { ringsOf } from '@/entities/galaxy/components';
import { shortName } from '@/entities/parameter/owners';
import type { Param } from '@/entities/parameter/param';
import { settingOf, withValues } from '@/entities/parameter/setting';
import { SettingRow } from '@/features/parameters/SettingRow';
import { withKey } from '@/shared/lib/options';
import { useGalaxySheet } from './context';
import { ValuesRow } from './ValuesRow';

// The row of a parameter in the sheet of a galaxy, in the model and in the list of parameters. A
// parameter with several values, e.g. one per ring, is a ValuesRow, any other a SettingRow. Whether
// the parameter is free, and its limits, are set in the fit. If the file of the parameters already
// has such settings, they stay when the value changes.
export function ParamLine({
  param,
  limit = Infinity,
  open,
  onOpen,
  current,
}: {
  param: Param;
  // The largest length that the slider reaches, e.g. the zmax of the height of a trait
  limit?: number;
  // Whether the values are unfolded, if there are several
  open: boolean;
  onOpen: () => void;
  // Whether this is the row that the keys of the list act on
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
