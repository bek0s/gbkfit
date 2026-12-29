import {
  formLabel,
  formsOf,
  optionTitle,
  propertiesOf,
  requiredOf,
  withKey,
  type Options,
  type Schema,
} from '@/entities/library/schema';
import { ChoiceBox } from '@/shared/ui/field/Select';
import { Row } from '@/shared/ui/sheet/Row';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { OptionRow, type RowsContext } from './OptionRows';

// The rows of a part of its own: the form of its type (if it has several,
// e.g. a Gaussian by its dispersion, its FWHM, the axes of a beam, or a
// header), and its options. A form is told by its required options (see
// formsOf): those still to give are null, not left out, so that the form
// stays as it is chosen or emptied. An option that makes another form
// (e.g. the error map of a noise, in the form of an RMS) has a row only
// once it is given; its problems are at the option that makes this one.
export function OwnRows({
  ctx,
  family,
  path,
  value,
  onChange,
}: {
  ctx: RowsContext;
  family: string;
  path: (string | number)[];
  value: Options;
  onChange: (value: Options) => void;
}) {
  const { defs } = ctx;
  const { form, forms } = formsOf(defs, family, value);
  const properties = form ? propertiesOf(form) : {};
  const others = forms.filter((m) => m !== form);
  const keys = Object.keys(properties).filter((key) => key !== 'type');
  const makes = keys.find((key) => !others.some((m) => key in propertiesOf(m)));
  const elsewhere = keys.filter(
    (key) =>
      makes &&
      value[key] == null &&
      !requiredOf(form).includes(key) &&
      others.some((m) => requiredOf(m).includes(key)),
  );
  const row = (key: string) => (
    <OptionRow
      key={key}
      ctx={ctx}
      name={key}
      node={properties[key]}
      value={value[key]}
      path={[...path, key]}
      onChange={(next) =>
        onChange(
          withKey(
            value,
            key,
            next === undefined && form && requiredOf(form).includes(key) ? null : next,
          ),
        )
      }
    />
  );
  return (
    <>
      {forms.length > 1 && form && (
        <Row
          label="Given by"
          control={
            <FormPick
              forms={forms}
              form={form}
              onPick={(next) => {
                // (the options of the new form that the old has kept, but
                // those that made the old one (e.g. the error map of a
                // noise, which one of an RMS can take too); its required
                // others to give)
                const made = requiredOf(form).filter((key) => !requiredOf(next).includes(key));
                const kept = Object.keys(propertiesOf(next)).filter(
                  (key) => key in value && !made.includes(key),
                );
                const given = requiredOf(next).filter((key) => !(key in value));
                onChange({
                  type: value.type,
                  ...Object.fromEntries(kept.map((key) => [key, value[key]])),
                  ...Object.fromEntries(given.map((key) => [key, null])),
                });
              }}
            />
          }
        />
      )}
      {keys
        .filter((key) => !elsewhere.includes(key))
        .map((key) =>
          key === makes
            ? elsewhere.reduce(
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
    </>
  );
}

// The forms of a type to choose, each by what sets it apart (see
// formLabel: e.g. 'Major FWHM, Minor FWHM')
function FormPick({
  forms,
  form,
  onPick,
}: {
  forms: Schema[];
  form: Schema;
  onPick: (form: Schema) => void;
}) {
  const label = (m: Schema) => formLabel(m, forms);
  return (
    <ChoiceBox
      label="The form of its options"
      text={label(form)}
      entries={forms.map((m) => ({
        label: label(m),
        current: m === form,
        onClick: () => m !== form && onPick(m),
      }))}
    />
  );
}
