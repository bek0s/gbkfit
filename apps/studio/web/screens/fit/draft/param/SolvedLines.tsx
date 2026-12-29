import { titleOf } from '@/entities/library/schema';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { Line } from './Lines';
import { nameOf, type FitRowProps } from './row';
import { priorText } from './words';

// What solved values are, to a fit
export const SOLVED_NOTE =
  'Solved: each value comes from the data, by exact formulas at every step of the fit; not a free parameter';

// Whether a parameter that the data can give, a flux scale, is solved from them, with
// the prior of its values as the file has it, or has values of its own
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
        <Line title="Prior">
          <span>{prior()}</span>
        </Line>
      )}
      {param.solve && setting.kind !== 'tied' && (
        <Line title="Solved" about={SOLVED_NOTE}>
          <ChoiceBox
            label={`Whether ${nameOf(param)} is solved`}
            text={choice(isSolved)}
            faint={!isSolved}
            entries={[true, false].map((isOn) => ({
              label: choice(isOn),
              current: isSolved === isOn,
              onClick: () => isSolved !== isOn && onSolved(isOn),
            }))}
          />
        </Line>
      )}
    </>
  );
}
