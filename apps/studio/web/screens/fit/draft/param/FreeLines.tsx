import {
  memberOf,
  optionAbout,
  optionTitle,
  propertiesOf,
  titleOf,
  typesOf,
  type Defs,
} from '@/entities/library/schema';
import { freeOption, SEVERAL, withFreeOption } from '@/entities/parameter/elements';
import { priorFits } from '@/entities/parameter/priors';
import { significant } from '@/shared/lib/format';
import { isObject, withKey, type Options } from '@/shared/lib/options';
import { unitText } from '@/shared/lib/units';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { useProblemsAt } from '@/shared/ui/state/ProblemsProvider';
import { OpenedLine, OpenedLines, NumberLine } from './OpenedLines';
import { limitsInFit, paramTitle, type FitRowProps } from './row';

// The lines of the other options of a free parameter: its prior and the numbers that the fitter
// uses. They are faint if the parameter is fixed.
export function FreeLines(props: FitRowProps) {
  const { param, setting, property, path, takes, onSet } = props;
  const isFree = setting.kind === 'free';
  return (
    <OpenedLines isOff={!isFree}>
      <PriorLines {...props} />
      {takes.numbers.map(({ key, title, about, given, unset }) => {
        const own = freeOption(property, key);
        return (
          <NumberLine
            key={key}
            path={[...path, key]}
            title={title}
            about={given === null && unset ? `${about}\nWithout one: ${unset}` : about}
            unset={given === null ? 'auto' : String(given)}
            label={`${title}: ${paramTitle(param)}`}
            value={own}
            isDisabled={!isFree}
            onChange={(value) => onSet(withFreeOption(property, key, value))}
          >
            {key === 'step' && stepText(own ?? given, param)}
          </NumberLine>
        );
      })}
    </OpenedLines>
  );
}

// The prior of a free parameter, and under it the numbers of the prior. The menu has only the
// priors that say something about the parameter.
function PriorLines({ param, setting, property, path, takes, defs, onSet }: FitRowProps) {
  const isFree = setting.kind === 'free';
  const name = paramTitle(param);
  const prior = freeOption(property, 'prior');
  const own = isObject(prior) ? prior : null;
  const type = own && String(own.type);
  const isBad = useProblemsAt([...path, 'prior'], true) === 'error';
  const set = (next: Options | undefined) => onSet(withFreeOption(property, 'prior', next));
  // The numbers of a new prior start from the value and the limits of the parameter
  const [min, max] = limitsInFit(param, property);
  const mean = 'values' in setting ? setting.values[0] : undefined;
  const known: Record<string, number | null | undefined> = { mean, min, max };
  const startOf = (next: string): Options => {
    const keys = numbersOf(defs, next).filter((key) => known[key] != null);
    return { type: next, ...Object.fromEntries(keys.map((key) => [key, known[key]])) };
  };
  const canTake = (other: string) =>
    other === type || (numbersOf(defs, other).length > 0 && priorFits(other, param));
  const none = takes.samples ? 'Uniform' : 'None';
  const text = () => {
    if (type !== null) return titleOf(defs, 'prior', type);
    return prior === SEVERAL ? SEVERAL : none;
  };
  return (
    <>
      <OpenedLine title="Prior" about={optionAbout(propertiesOf(defs?.FreeElement).prior, 'prior')}>
        <ChoiceBox
          label={`The prior of ${name}`}
          text={text()}
          faint={prior === undefined}
          invalid={isBad}
          disabled={!isFree}
          entries={[
            {
              label: none,
              description: takes.samples ? 'From min to max' : undefined,
              current: prior === undefined,
              onClick: () => set(undefined),
            },
            ...typesOf(defs, 'prior')
              .filter((choice) => canTake(choice.value))
              .map(({ value, label, description }) => ({
                label,
                description,
                current: value === type,
                onClick: () => value !== type && set(startOf(value)),
              })),
          ]}
        />
      </OpenedLine>
      {own &&
        type !== null &&
        numbersOf(defs, type).map((key) => {
          const node = propertiesOf(memberOf(defs, 'prior', type))[key];
          return (
            <NumberLine
              key={key}
              path={[...path, 'prior', key]}
              title={optionTitle(node, key)}
              about={optionAbout(node, key)}
              unset={typeof node?.default === 'number' ? String(node.default) : 'needed'}
              label={`${name}: ${key} of its prior`}
              value={own[key]}
              isDisabled={!isFree}
              isInner
              onChange={(value) => set(withKey(own, key, value))}
            />
          );
        })}
    </>
  );
}

// The names of the options of a type of prior if all of them are numbers. Otherwise there are none,
// as such a prior is set in the file, e.g. a distribution of SciPy.
function numbersOf(defs: Defs | undefined, type: string): string[] {
  const { type: _, ...options } = propertiesOf(memberOf(defs, 'prior', type));
  return Object.values(options).every((node) => node.type === 'number') ? Object.keys(options) : [];
}

// A relative step of the finite differences, in the unit of the parameter
function stepText(step: unknown, { step_scale: scale, unit }: FitRowProps['param']): string | null {
  if (typeof step !== 'number' || scale === null) return null;
  return ['=', significant(step * scale, 3), unitText(unit)].filter(Boolean).join(' ');
}
