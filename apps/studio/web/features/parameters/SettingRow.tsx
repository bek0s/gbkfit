import type { Param, Properties } from '@/entities/parameter/param';
import { settingOf, withValues } from '@/entities/parameter/setting';
import { valuesText } from '@/entities/parameter/text';
import { tiedValues } from '@/entities/parameter/ties';
import { unitText } from '@/shared/lib/units';
import { settled } from '@/shared/lib/values';
import { Row } from '@/shared/ui/sheet/Row';
import { Note } from '@/shared/ui/state/Note';
import { ExpressionBox, ParamRow } from './ParamRow';
import styles from './SettingRow.module.css';

// A parameter of a galaxy or a lens as a row of its sheet, as its property sets it: one
// value is typed in its box, or set by the slider at its side (see ParamRow). The box
// takes an expression too, which the parameter then follows: it shows the expression, its
// value now beside it, and a number typed in it frees the parameter. One set otherwise in
// its params block, e.g. by element, says so.
export function SettingRow({
  param,
  title,
  params,
  properties,
  field,
  current,
  onSet,
}: {
  param: Param;
  title: string;
  // All those that an expression can name, and their properties
  params: Param[];
  properties: Properties;
  // The half-width of the field of the view (arcsec), for the reach of the sliders of
  // lengths and positions
  field: number;
  // Whether the keys of its list act on it
  current?: boolean;
  onSet: (property: unknown) => void;
}) {
  const setting = settingOf(properties, param);
  if ('values' in setting)
    return (
      <ParamRow
        param={param}
        title={title}
        value={setting.values[0] ?? param.default ?? 0}
        field={field}
        current={current}
        onValue={(value) => onSet(withValues(properties[param.name], param, [value]))}
        onText={onSet}
      />
    );
  const row = {
    label: title,
    about: [param.description, param.name].filter(Boolean).join('\n'),
    unit: unitText(param.unit),
    current,
  };
  if (setting.kind !== 'tied')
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
  const now = tiedValues(setting.expression, properties, params);
  return (
    <Row
      {...row}
      control={
        <>
          <ExpressionBox
            expression={setting.expression}
            label={title}
            onText={onSet}
            onNumber={(typed) => {
              const value = settled(typed, param);
              if (value !== null) onSet(value);
            }}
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
