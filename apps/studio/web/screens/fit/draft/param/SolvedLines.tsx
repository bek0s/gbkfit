import { titleOf } from '@/entities/library/schema';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { OpenedLine } from './OpenedLines';
import { paramTitle, type FitRowProps } from './row';
import { priorText } from './words';

// What it means for a fit that values are solved
export const SOLVED_NOTE =
  'Solved: each value comes from the data, by exact formulas at every step of the fit; not a free parameter';

// For a flux scale, which the data can give: whether it is solved from the data or has a value of
// its own. A flux scale that is solved also has a line with the prior of its values, as the file
// has it.
export function SolvedLines({ param, setting, defs, onSolved }: FitRowProps) {
  const isSolved = setting.kind === 'solved';
  const choice = (isOn: boolean) => (isOn ? 'From the data' : 'No');
  const prior = () => {
    if (setting.kind !== 'solved') return null;
    const { type, ...options } = setting.solve;
    return priorText(titleOf(defs, 'solve', String(type)), options);
  };
  return (
    <>
      {isSolved && (
        <OpenedLine title="Prior">
          <span>{prior()}</span>
        </OpenedLine>
      )}
      {param.solve && setting.kind !== 'tied' && (
        <OpenedLine title="Solved" about={SOLVED_NOTE}>
          <ChoiceBox
            label={`Whether ${paramTitle(param)} is solved`}
            text={choice(isSolved)}
            faint={!isSolved}
            entries={[true, false].map((isOn) => ({
              label: choice(isOn),
              current: isSolved === isOn,
              onClick: () => isSolved !== isOn && onSolved(isOn),
            }))}
          />
        </OpenedLine>
      )}
    </>
  );
}
