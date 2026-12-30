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
  // Its options that have their place elsewhere, e.g. the name of a piece
  apart?: string[];
  // The titles of options whose own would not say here what they are of
  titles?: Record<string, string>;
}

// The options of a member of a family, a row each: the form of its type, if it
// has several, e.g. a Gaussian by its dispersion, by its FWHM or by the axes of
// a beam, and its options. The options that a form requires say which it is (see
// formsOf): of a type of several forms, those that have no value are null, so
// that the form stays as it was chosen.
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
  // The option that makes this form, and those that make another one, e.g. the
  // error map of a noise, in the form of an RMS: they have a row once they are
  // given, and until then their problems are at the one that makes this form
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

// The options of a member in another form of its type: those that the form has
// too, but those that made the old one, e.g. the error map of a noise, which one
// of an RMS can take too; and of those it requires, the others as the library
// starts them, or without a value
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
