// The radii at which a component is defined on its midplane: its rings, its shells, or the nodes of
// a spheroid
import { useEffect, useEffectEvent, useState } from 'react';
import { memberOf, requiredOf } from '@/entities/library/schema';
import { inSentence } from '@/shared/lib/format';
import { roundNear } from '@/shared/lib/numbers';
import { isObject, type Options, type Path } from '@/shared/lib/options';
import { RemoveButton } from '@/shared/ui/button/RemoveButton';
import { ListInput } from '@/shared/ui/field/ListInput';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { Select } from '@/shared/ui/field/Select';
import { AddButton } from '@/shared/ui/sheet/AddMenu';
import { Row } from '@/shared/ui/sheet/Row';
import { useGalaxySheet } from '../context';
import { PartOptions } from './Member';
import { ItemPart, PartItem, useShowItem } from './PartItem';
import styles from './Rings.module.css';
import { ringsWords } from './words';

// The item of the radii of a component, and of the options that go with them. A spheroid does not
// need nodes: without them, its traits have nodes at 0 and at the largest radius. Its nodes can
// therefore be added and removed.
export function Rings({
  component,
  path,
  option,
  title,
  options,
}: {
  component: Options;
  // The path of the component
  path: Path;
  // The option of the radii, and the other options in this item
  option: string;
  title: string;
  options: string[];
}) {
  const { defs, draft, set, kpcPerArcsec } = useGalaxySheet();
  const show = useShowItem();
  const nodes = [...path, option];
  const value = component[option] ?? undefined;
  const radii = draft.nodeRadii[path[1] as number] ?? null;
  const unit = inSentence(title);
  const isRequired = requiredOf(memberOf(defs, 'component', component.type)).includes(option);
  const add = () => {
    set(nodes, { max: typeof component.rmax === 'number' ? component.rmax : 10, len: 5 });
    show(option);
  };
  return (
    <PartItem
      id={option}
      title={title}
      keys={option}
      path={nodes}
      summary={
        value === undefined
          ? 'at 0 and its largest radius'
          : radii
            ? ringsWords(radii, kpcPerArcsec)
            : ''
      }
      add={value === undefined && !isRequired && <AddButton what={unit} onClick={add} />}
    >
      {value !== undefined && (
        <Radii
          unit={unit}
          value={value}
          radii={radii ?? []}
          areCurrent={draft.isDescribed}
          onChange={(next) => set(nodes, next)}
          onRemove={isRequired ? undefined : () => set(nodes, undefined)}
        />
      )}
      <PartOptions family="component" path={path} keys={options} />
    </PartItem>
  );
}

type Form = 'sep' | 'len' | 'list';

const FORMS: { value: Form; label: string }[] = [
  { value: 'sep', label: 'Evenly, every so far' },
  { value: 'len', label: 'Evenly, so many' },
  { value: 'list', label: 'At the radii given' },
];

// Undefined if the value has none of the forms
const formOf = (value: unknown): Form | undefined => {
  if (Array.isArray(value)) return 'list';
  if (!isObject(value)) return undefined;
  return 'len' in value ? 'len' : 'sep';
};

const isPositive = (value: number) => Number.isFinite(value) && value > 0;
const isCount = (value: number) => Number.isInteger(value) && value >= 2;

// How the radii are given: {max, sep}, {max, len} or a list. Marks along a line show where they
// are. A change of the form keeps the largest radius, and as nearly as it can the number of radii.
function Radii({
  unit,
  value,
  radii,
  areCurrent,
  onChange,
  onRemove,
}: {
  unit: string;
  value: unknown;
  // The radii that the value gives; empty if the value is not valid
  radii: number[];
  // Whether the radii are those of the value, and not of an earlier one
  areCurrent: boolean;
  onChange: (value: unknown) => void;
  onRemove?: () => void;
}) {
  const form = formOf(value);
  const max = radii.at(-1) ?? 16;
  const options = isObject(value) ? value : {};
  // A new form is made from the radii. If the value has just changed, it waits for the new radii.
  const [chosen, setChosen] = useState<Form | null>(null);
  const toForm = useEffectEvent((next: Form) => {
    setChosen(null);
    const count = Math.max(radii.length, 2);
    if (next === 'sep') onChange({ max, sep: roundNear(max / (count - 1)) });
    else if (next === 'len') onChange({ max, len: count });
    else onChange(radii);
  });
  useEffect(() => {
    if (chosen !== null && areCurrent) toForm(chosen);
  }, [chosen, areCurrent]);
  const number = (key: string, label: string, valid: (value: number) => boolean) => (
    <NumberInput
      value={options[key]}
      label={label}
      valid={valid}
      settled
      onChange={(next) => onChange({ ...options, [key]: next })}
    />
  );
  return (
    <ItemPart>
      <Row
        label="Radii"
        control={
          <>
            <Select
              label={`How the ${unit} are given`}
              value={chosen ?? form ?? value}
              options={FORMS}
              onChange={setChosen}
            />
            {onRemove && <RemoveButton label={`Remove the ${unit}`} onClick={onRemove} />}
          </>
        }
      />
      {Array.isArray(value) && (
        <Row
          label="List"
          unit="″"
          control={
            <ListInput
              value={value}
              label="The radii (arcsec)"
              valid={Number.isFinite}
              least={2}
              settled
              lines={2}
              onChange={onChange}
            />
          }
        />
      )}
      {isObject(value) && (
        <>
          <Row
            label="Largest radius"
            unit="″"
            control={number('max', 'The largest radius', isPositive)}
          />
          {form === 'sep' ? (
            <Row
              label="Separation"
              unit="″"
              control={number('sep', 'The separation', isPositive)}
            />
          ) : (
            <Row label="Number" control={number('len', 'The number', isCount)} />
          )}
        </>
      )}
      {radii.length > 0 && (
        <div className={styles.line} title={radii.map((radius) => `${radius}″`).join(', ')}>
          {radii.map((radius, i) => (
            <i key={i} style={{ left: `${(radius / (max || 1)) * 100}%` }} />
          ))}
        </div>
      )}
    </ItemPart>
  );
}
