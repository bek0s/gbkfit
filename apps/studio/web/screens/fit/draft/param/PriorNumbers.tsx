import {
  formsOfNode,
  memberOf,
  optionAbout,
  optionTitle,
  propertiesOf,
  type Defs,
  type Schema,
} from '@/entities/library/schema';
import { withKey, type Options, type Path } from '@/shared/lib/options';
import { NumberLine } from './OpenedLines';

// The options of a type of prior that are numbers, by their names. `family` is 'prior', or 'solve'
// for the prior of values that are solved.
export function numberOptions(
  defs: Defs | undefined,
  family: 'prior' | 'solve',
  type: string,
): Record<string, Schema> {
  const { type: _, ...options } = propertiesOf(memberOf(defs, family, type));
  return Object.fromEntries(
    Object.entries(options).filter(([, node]) =>
      formsOfNode(node, defs ?? {}).every((form) => form.type === 'number'),
    ),
  );
}

// A line for each number of a prior
export function PriorNumbers({
  defs,
  family,
  prior,
  path,
  name,
  isDisabled = false,
  onChange,
}: {
  defs: Defs | undefined;
  family: 'prior' | 'solve';
  prior: Options;
  path: Path;
  // The title of the parameter
  name: string;
  isDisabled?: boolean;
  onChange: (prior: Options) => void;
}) {
  return Object.entries(numberOptions(defs, family, String(prior.type))).map(([key, node]) => (
    <NumberLine
      key={key}
      path={[...path, key]}
      title={optionTitle(node, key)}
      about={optionAbout(node, key)}
      unset={unsetText(node)}
      label={`${name}: ${key} of its prior`}
      value={prior[key]}
      isDisabled={isDisabled}
      isInner
      onChange={(value) => onChange(withKey(prior, key, value))}
    />
  ));
}

// The text of the box of a number that is not given
function unsetText(node: Schema): string {
  if (node.default === null) return 'none';
  return typeof node.default === 'number' ? String(node.default) : 'needed';
}
