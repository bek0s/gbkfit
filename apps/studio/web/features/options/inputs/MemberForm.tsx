import type { ReactNode } from 'react';
import { startOfMember } from '@/entities/library/newItems';
import {
  formLabel,
  formsOf,
  optionTitle,
  propertiesOf,
  requiredOf,
  type Schema,
} from '@/entities/library/schema';
import type { Options, Path } from '@/shared/lib/options';
import { RemoveButton } from '@/shared/ui/button/RemoveButton';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { Row } from '@/shared/ui/sheet/Row';
import { Failure } from '@/shared/ui/state/Note';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useOptionsScope } from '../context';
import type { HasRows } from '../option';

export interface MemberProps {
  family: string;
  value: Options;
  onChange: (value: Options) => void;
  path: Path;
  // The options that are shown elsewhere, e.g. the name of a piece
  apart?: string[];
  // Titles in place of those in the schema, for options whose own title is not clear here
  titles?: Record<string, string>;
}

// The rows of a member of a family: the menu of the forms of its type, if there are several, and
// its options. A Gaussian, for example, is given by its dispersion, by its FWHM or by the axes of a
// beam.
//
// The required options that are present tell which form a member has (see formsOf). A required
// option without a value is set to null, so that the chosen form stays.
export function MemberForm({
  family,
  value,
  onChange,
  path,
  apart = [],
  titles = {},
  Rows,
}: MemberProps & HasRows) {
  const { defs } = useOptionsScope();
  const { form, forms } = formsOf(defs, family, value);
  if (!form) return null;
  const properties = Object.fromEntries(
    Object.entries(propertiesOf(form)).map(([key, node]): [string, Schema] => [
      key,
      key in titles ? { ...node, title: titles[key] } : node,
    ]),
  );
  const required = needs(form);
  const others = forms.filter((each) => each !== form);
  const isHere = (key: string) => key !== 'type' && !apart.includes(key);
  const keys = Object.keys(properties).filter(isHere);
  // A form is chosen by the options that it requires. An option that another form requires has no
  // row here until it has a value, e.g. the error map of a noise in the form with an RMS. The
  // problems of such an option are shown at the option that chooses the present form.
  const maker = keys.find((key) => !others.some((each) => key in propertiesOf(each)));
  const elsewhere = keys.filter(
    (key) =>
      maker !== undefined &&
      value[key] == null &&
      !required.includes(key) &&
      others.some((each) => needs(each).includes(key)),
  );
  const unknown = Object.keys(value).filter((key) => isHere(key) && !(key in properties));
  const set = (next: Options) => {
    const emptied =
      forms.length > 1 ? required.filter((key) => key in value && !(key in next)) : [];
    onChange({ ...next, ...Object.fromEntries(emptied.map((key) => [key, null])) });
  };
  const row = (key: string) => (
    <Rows key={key} node={{ properties }} keys={[key]} value={value} onChange={set} path={path} />
  );
  return (
    <>
      {forms.length > 1 && (
        <Row
          label="Given by"
          control={
            <ChoiceBox
              label="The form of its options"
              text={formLabel(form, forms)}
              entries={forms.map((each) => ({
                label: formLabel(each, forms),
                current: each === form,
                onClick: () => each !== form && onChange(inForm(each, value, form)),
              }))}
            />
          }
        />
      )}
      {keys
        .filter((key) => !elsewhere.includes(key))
        .map((key) =>
          key === maker
            ? elsewhere.reduce<ReactNode>(
                (shown, other) => (
                  <ProblemField
                    key={key}
                    path={[...path, other]}
                    label={optionTitle(properties[key], key)}
                  >
                    {shown}
                  </ProblemField>
                ),
                row(key),
              )
            : row(key),
        )}
      {unknown.map((key) => (
        <Row
          key={key}
          label={key}
          about="An option that this type does not take"
          control={
            <>
              <Failure inline>{JSON.stringify(value[key])}</Failure>
              <RemoveButton
                label={`Remove ${key}`}
                onClick={() =>
                  onChange(Object.fromEntries(Object.entries(value).filter(([k]) => k !== key)))
                }
              />
            </>
          }
        />
      ))}
    </>
  );
}

const needs = (form: Schema) => requiredOf(form).filter((key) => key !== 'type');

// Change a member to another form of its type. The options that the new form has too are kept,
// except those that chose the old form. The noise with an RMS, for example, also accepts an error
// map, but this must go. The other required options start as in the library, or without a value.
function inForm(form: Schema, value: Options, old: Schema): Options {
  const made = needs(old).filter((key) => !needs(form).includes(key));
  const kept = Object.keys(propertiesOf(form)).filter((key) => key in value && !made.includes(key));
  const start = startOfMember(form);
  const given = needs(form).filter((key) => !(key in value));
  return {
    type: value.type,
    ...Object.fromEntries(kept.map((key) => [key, value[key]])),
    ...Object.fromEntries(given.map((key) => [key, start[key] ?? null])),
  };
}
