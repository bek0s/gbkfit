// The row of a parameter of a new run. In the columns of the list it has the title and the unit,
// the value, which is the start value of a free parameter, the limits, and whether the fit frees
// it. A line under the limits shows where the value is between them. Nothing in the row moves when
// the parameter is freed or opened.
//
// If the user types an expression in the box of the value, the parameter follows it. The expression
// then takes the place of all boxes. If the library finds an option wrong, its box is marked and
// keeps what was typed.
//
// An open row has more lines: the name of the parameter in the files, whether it is solved from the
// data if it can be, a slider with walls at the limits, the prior, the numbers that the fitter
// uses, what the parameter is tied to, and what gives it its properties.
//
// A parameter with several values, e.g. one for each ring, has the same row. Its boxes set all
// values at once, and its open row has a table of the values in place of the slider. A parameter
// that is solved from the data says so.
import { PASTE_NOTE } from '@/entities/parameter/pasted';
import { withValues } from '@/entities/parameter/setting';
import { LimitLine } from '@/features/parameters/LimitLine';
import { ExpressionBox } from '@/features/parameters/ParamRow';
import { PasteColumns } from '@/features/parameters/ValuesTable';
import { unitText } from '@/shared/lib/units';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { isOwnClick } from '@/shared/ui/hooks/clicks';
import { Chevron } from '@/shared/ui/icons/signs';
import { useProblemsAt } from '@/shared/ui/state/ProblemsProvider';
import { EachValue } from './EachValue';
import styles from './FitRow.module.css';
import { FreeBox } from './FreeBox';
import { FreeLines } from './FreeLines';
import { LimitBox } from './LimitInput';
import { LimitTrack } from './LimitTrack';
import { OpenedLines } from './OpenedLines';
import { withPasted } from './pastedProperty';
import { PriorMark } from './PriorMark';
import { COLUMNS, limitsInFit, paramTitle, type FitRowProps } from './row';
import { SetBy } from './SetBy';
import { SOLVED_NOTE, SolvedChoice, SolvedPrior } from './SolvedLines';
import { TiedTo } from './TiedTo';
import { endsText, fitSettingText, unsetText } from './words';

// The most characters that the box of the value shows
const CHARS = 7;

export function FitRow(props: FitRowProps) {
  const { param, setting, property, radii, isOpen, isCurrent, onOpen, onSet } = props;
  const unit = unitText(param.unit);
  const isOfSeveral = param.size > 1;
  const row = (
    <div
      role="presentation"
      className={styles.row}
      data-open={isOpen || undefined}
      data-current={isCurrent || undefined}
      data-line={isOfSeveral ? 0 : undefined}
      onClick={(event) => {
        if (!isOwnClick(event)) onOpen();
      }}
    >
      <div className={styles.title}>
        <Chevron open={isOpen} className={styles.chevron} />
        <b title={[param.description, param.name].filter(Boolean).join('\n')}>
          {paramTitle(param)}
          {unit && <i>{unit}</i>}
        </b>
        {setting.kind === 'free' && <PriorMark {...props} />}
      </div>
      <Boxes {...props} />
      {isOpen && <Opened {...props} />}
    </div>
  );
  if (!isOfSeveral) return row;
  const paste = (column: number, numbers: (number | undefined)[]) => {
    const pasted = withPasted(param, property, COLUMNS[column], numbers);
    if (pasted === null) return null;
    if ('refused' in pasted) return pasted.refused;
    onSet(pasted.property);
    return null;
  };
  return (
    <PasteColumns size={param.size} radii={radii} onPaste={paste}>
      {row}
    </PasteColumns>
  );
}

// The boxes of the value and the limits, and whether the parameter is free. If the parameter
// follows an expression, or if something else gives its value, that takes the place of the boxes.
function Boxes(props: FitRowProps) {
  const { param, setting, property, path, onFree, onSet, onTie, isTying, onTying } = props;
  const isFree = setting.kind === 'free';
  const isBad = useProblemsAt(isFree ? [...path, 'value'] : path, true) === 'error';
  const name = paramTitle(param);
  if (setting.kind === 'tied' || isTying)
    return (
      <ExpressionBox
        // A new box when the user starts to type an expression, as only a new box takes the focus
        key={String(isTying)}
        expression={setting.kind === 'tied' ? setting.expression : ''}
        label={`${name}: what it follows`}
        placeholder="e.g. 2 * disk_incl"
        autoFocus={isTying}
        bad={isBad}
        onText={onTie}
        onNumber={(value) => onSet(withValues(undefined, param, [value]))}
        onDone={() => isTying && onTying(false)}
      />
    );
  if (!('values' in setting))
    return (
      <span
        className={styles.set}
        data-bad={isBad || undefined}
        title={setting.kind === 'solved' ? SOLVED_NOTE : 'Set in the file'}
      >
        {fitSettingText(setting)}
      </span>
    );
  const { values } = setting;
  const isOfSeveral = param.size > 1;
  const isOne = property !== undefined && values.every((value) => value === values[0]);
  return (
    <>
      <NumberInput
        value={isOne ? values[0] : undefined}
        label={isOfSeveral ? `${name}: every value` : name}
        placeholder={values.length > 1 ? endsText(values) : unsetText(param, property, isBad)}
        title={
          isOfSeveral
            ? `Sets all ${param.size} values at once: open the row for each\n${PASTE_NOTE}`
            : undefined
        }
        chars={CHARS}
        settled={isOfSeveral}
        invalid={isBad}
        onChange={(value) => onSet(withValues(property, param, [value]))}
        onText={onTie}
      />
      <LimitBox {...props} end="min" />
      <LimitBox {...props} end="max" />
      <FreeBox name={name} free={isFree && setting.held > 0 ? 'mixed' : isFree} onFree={onFree} />
      {isFree && (
        <LimitLine
          className={styles.limits}
          limits={limitsInFit(param, property)}
          values={values}
        />
      )}
    </>
  );
}

function Opened(props: FitRowProps) {
  const { param, setting } = props;
  const values = 'values' in setting ? setting.values : null;
  return (
    <OpenedLines className={styles.more}>
      <span className={styles.name} data-own-click title="Its name in the files">
        {param.name}
      </span>
      <SolvedChoice {...props} />
      {values &&
        (param.size > 1 ? (
          <EachValue {...props} />
        ) : (
          values.length > 0 && <LimitTrack {...props} value={values[0]} />
        ))}
      {values && <FreeLines {...props} />}
      <SolvedPrior {...props} />
      {setting.kind !== 'other' && <TiedTo {...props} />}
      <SetBy {...props} />
    </OpenedLines>
  );
}
