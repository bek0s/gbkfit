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

// The row of a parameter in the sheet of a galaxy or a lens, for any property. A single value has a
// box and a slider (see ParamRow). An expression typed in the box ties the parameter: the row then
// shows the expression and its present value, and a number typed there unties it. Any other
// property, e.g. values by element, is named but not edited.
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
  // All parameters that an expression can name, and their properties
  params: Param[];
  properties: Properties;
  // The half-width of the field of the view (arcsec). The sliders of lengths and positions reach as
  // far.
  field: number;
  // Whether the arrow keys of the list act on this row
  current?: boolean;
  onSet: (property: unknown) => void;
}) {
  const setting = settingOf(properties, param);
  if ('values' in setting)
    return (
      <ParamRow
        param={param}
        title={title}
        value={setting.values[0]}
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
