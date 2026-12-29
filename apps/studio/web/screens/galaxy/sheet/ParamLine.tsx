import { ringsOf } from '@/entities/galaxy/components';
import { withKey } from '@/entities/library/schema';
import { shortName } from '@/entities/parameter/owners';
import type { Param } from '@/entities/parameter/param';
import { settingOf, withValues } from '@/entities/parameter/setting';
import { valuesText } from '@/entities/parameter/text';
import { tiedValues } from '@/entities/parameter/ties';
import { ExpressionBox, ParamRow } from '@/features/parameters/ParamRow';
import { unitText } from '@/shared/lib/units';
import { settled } from '@/shared/lib/values';
import { Row } from '@/shared/ui/sheet/Row';
import { Note } from '@/shared/ui/state/Note';
import { useGalaxySheet } from './context';
import styles from './ParamLine.module.css';
import { ValuesRow } from './ValuesRow';

// A parameter of a galaxy as a row of its sheet, in the model and in the list of
// the parameters. One value is typed in its box, or set by the slider at its side
// (see ParamRow); several, e.g. one per ring, as ValuesRow says. Any box takes an
// expression too, which the parameter then follows: the box shows it, its value
// now beside it, and a number typed in it frees the parameter. One set otherwise
// in its params block, e.g. by element, says so. Whether a fit frees it, and its
// limits then, are set in the fit; those that its params block gives are kept as
// its value changes.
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
  const property = properties[param.name];
  const set = (next: unknown) =>
    draft.edit(({ properties }) => ({ properties: withKey(properties, param.name, next) }));
  const field = Math.min(sheet.field, limit);
  const title = param.title ?? shortName(param, options, params);
  if ('values' in setting) {
    const setValues = (values: number[]) => set(withValues(property, param, values));
    const row = {
      param,
      title,
      field,
      current,
      onText: set,
    };
    return param.size === 1 ? (
      <ParamRow
        {...row}
        value={setting.values[0] ?? param.default ?? 0}
        onValue={(v) => setValues([v])}
      />
    ) : (
      <ValuesRow
        {...row}
        values={setting.values}
        rings={ringsOf(options, param.owner)}
        open={open}
        onOpen={onOpen}
        onValues={setValues}
      />
    );
  }
  const row = {
    label: title,
    about: [param.description, param.name].filter(Boolean).join('\n'),
    unit: unitText(param.unit),
    current,
  };
  if (setting.kind === 'tied') {
    const now = tiedValues(setting.expression, properties, params);
    const untie = (value: number) => {
      const v = settled(value, param);
      if (v !== null) set(v);
    };
    return (
      <Row
        {...row}
        control={
          <>
            <ExpressionBox
              expression={setting.expression}
              label={title}
              onText={set}
              onNumber={untie}
            />
            {now.length > 0 && (
              <span className={styles.now} title="Its value now">
                {valuesText(now)}
              </span>
            )}
          </>
        }
      />
    );
  }
  return (
    <Row
      {...row}
      control={
        <Note inline title="By element, solved from the data, or by a transform">
          Set in its params
        </Note>
      }
    />
  );
}
