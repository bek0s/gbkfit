// A parameter of a new run as a row of its list: its title and unit, its value, the start
// of a free one, its limits, over a line that shows where the value is between them, and
// whether the fit frees it, in the columns of the list. Nothing of it moves as it is freed
// or opened. An expression typed in the box of its value is what it then follows, shown
// in the place of them all.
//
// Opened, under them: its name in the files, a slider whose walls are its limits, its
// prior, the numbers that the fitter takes, what it is tied to, and what gives it its
// properties. What the library finds wrong with an option marks the box of that option,
// which stays as typed.
//
// A parameter of several values, e.g. one for each ring, has the same row, whose boxes set
// all of them at once; opened, a table sets each, in the place of the slider. One solved
// from the data says so.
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
import { SOLVED_NOTE, SolvedLines } from './SolvedLines';
import { TiedTo } from './TiedTo';
import { endsText, fitSettingText, unsetText } from './words';

// The characters that the box of its value shows, at most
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

// Its value and its limits in the columns of the list, and whether it is free; or what it
// follows, or what else gives its value, across them
function Boxes(props: FitRowProps) {
  const { param, setting, property, path, onFree, onSet, onTie, isTying, onTying } = props;
  const isFree = setting.kind === 'free';
  const isBad = useProblemsAt(isFree ? [...path, 'value'] : path, true) === 'error';
  const name = paramTitle(param);
  if (setting.kind === 'tied' || isTying)
    return (
      <ExpressionBox
        // Another as it starts to be typed, for its box to take the focus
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
      {values &&
        (param.size > 1 ? (
          <EachValue {...props} />
        ) : (
          values.length > 0 && <LimitTrack {...props} value={values[0]} />
        ))}
      {values && <FreeLines {...props} />}
      <SolvedLines {...props} />
      {setting.kind !== 'other' && <TiedTo {...props} />}
      <SetBy {...props} />
    </OpenedLines>
  );
}
