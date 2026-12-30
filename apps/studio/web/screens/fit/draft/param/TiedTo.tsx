import { ChoiceBox } from '@/shared/ui/field/Select';
import { OpenedLine } from './OpenedLines';
import { paramTitle, type FitRowProps } from './row';

const NONE = 'None: its own value';

// What a parameter is tied to. The menu has the other parameters by their titles in the list. An
// expression is typed in the box of the value.
export function TiedTo({ param, setting, ties, onTie, onTying }: FitRowProps) {
  const tie = setting.kind === 'tied' ? setting.expression.trim() : null;
  const choices = ties.flatMap(({ title, params }) =>
    params.map((other) => ({ name: other.name, label: `${paramTitle(other)}, ${title}` })),
  );
  const chosen = choices.find(({ name }) => name === tie);
  return (
    <OpenedLine
      title="Tied to"
      about="It takes the value of another parameter, or of an expression, as the fit changes it"
    >
      <ChoiceBox
        label={`What ${paramTitle(param)} is tied to`}
        text={chosen?.label ?? tie ?? NONE}
        faint={tie === null}
        returnFocus={false}
        entries={[
          { label: NONE, current: tie === null, onClick: () => onTie(null) },
          ...choices.map(({ name, label }) => ({
            label,
            description: name,
            current: name === tie,
            onClick: () => onTie(name),
          })),
          {
            label: 'An expression…',
            current: tie !== null && !chosen,
            onClick: () => onTying(true),
          },
        ]}
      />
    </OpenedLine>
  );
}
