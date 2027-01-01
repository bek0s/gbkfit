import { titleOf } from '@/entities/library/schema';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { useProblemsAt } from '@/shared/ui/state/ProblemsProvider';
import { OpenedLine } from './OpenedLines';
import { numberOptions, PriorNumbers } from './PriorNumbers';
import { paramTitle, type FitRowProps } from './row';
import { priorText } from './words';

// What it means for a fit that values are solved
export const SOLVED_NOTE =
  'Solved: each value comes from the data, by exact formulas at every step of the fit; not a free parameter';

// For a parameter that the data can give, e.g. a brightness or a flux scale: whether it is solved
// from the data or has a value of its own
export function SolvedChoice({ param, setting, path, onSolved }: FitRowProps) {
  const isSolved = setting.kind === 'solved';
  const isBad = useProblemsAt(path, true) === 'error';
  if (setting.kind === 'tied' || !(param.solve || isSolved)) return null;
  const choice = (isOn: boolean) => (isOn ? 'From the data' : 'No');
  return (
    <OpenedLine title="Solved" about={SOLVED_NOTE}>
      <ChoiceBox
        label={`Whether ${paramTitle(param)} is solved`}
        text={choice(isSolved)}
        faint={!isSolved}
        invalid={isSolved && isBad}
        entries={[true, false].map((isOn) => ({
          label: choice(isOn),
          current: isSolved === isOn,
          onClick: () => isSolved !== isOn && onSolved(isOn),
        }))}
      />
    </OpenedLine>
  );
}

// The prior of a parameter that is solved, with its numbers. Its other options are shown as the
// file has them.
export function SolvedPrior({ param, setting, path, defs, onSet }: FitRowProps) {
  if (setting.kind !== 'solved') return null;
  const { solve } = setting;
  const type = String(solve.type);
  const numbers = numberOptions(defs, 'solve', type);
  const others = Object.entries(solve).filter(([key]) => key !== 'type' && !(key in numbers));
  return (
    <>
      <OpenedLine title="Prior">
        <span>{priorText(titleOf(defs, 'solve', type), Object.fromEntries(others))}</span>
      </OpenedLine>
      <PriorNumbers
        defs={defs}
        family="solve"
        prior={solve}
        path={[...path, 'solve']}
        name={paramTitle(param)}
        onChange={(next) => onSet({ solve: next })}
      />
    </>
  );
}
