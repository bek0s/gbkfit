// The rings of a component, or its shells, or the nodes of a spheroid, radii on its
// midplane.
import { useState } from 'react';
import { ringRadii, roundStep } from '@/entities/galaxy/components';
import { ringUnit } from '@/entities/galaxy/parts';
import { isObject, memberOf, requiredOf, type Options, type Path } from '@/entities/library/schema';
import { RemoveButton } from '@/shared/ui/button/RemoveButton';
import { TextLines } from '@/shared/ui/field/Box';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import { savedText } from '@/shared/ui/field/saved';
import { Select } from '@/shared/ui/field/Select';
import { AddButton } from '@/shared/ui/sheet/AddMenu';
import { Row } from '@/shared/ui/sheet/Row';
import { useGalaxySheet } from '../context';
import { Item, ItemPart, useShowItem } from './Item';
import { PieceOptions } from './Member';
import styles from './Rings.module.css';
import { ringsWords } from './words';

// An item: how many they are and to what radius, and unfolded how they are given,
// and their options. The nodes that a component can be without, those of a spheroid,
// which are by default at 0 and its largest radius, can be added and removed.
export function Rings({
  component,
  path,
  option,
  title,
  options,
}: {
  component: Options;
  // That of the component
  path: Path;
  // Their own, and those that go with them
  option: string;
  title: string;
  options: string[];
}) {
  const { defs, set, kpcPerArcsec } = useGalaxySheet();
  const show = useShowItem();
  const nodes = [...path, option];
  const value = component[option] ?? undefined;
  const unit = ringUnit(component);
  const isRequired = requiredOf(memberOf(defs, 'component', component.type)).includes(option);
  const add = () => {
    set(nodes, { max: typeof component.rmax === 'number' ? component.rmax : 10, len: 5 });
    show(option);
  };
  return (
    <Item
      id={option}
      title={title}
      keys={option}
      path={nodes}
      summary={
        value === undefined ? 'at 0 and its largest radius' : ringsWords(value, kpcPerArcsec)
      }
      add={value === undefined && !isRequired && <AddButton what={unit} onClick={add} />}
    >
      {value !== undefined && (
        <Radii
          unit={unit}
          value={value}
          onChange={(next) => set(nodes, next)}
          onRemove={isRequired ? undefined : () => set(nodes, undefined)}
        />
      )}
      <PieceOptions family="component" path={path} keys={options} />
    </Item>
  );
}

type Form = 'sep' | 'len' | 'list';

const FORMS: { value: Form; label: string }[] = [
  { value: 'sep', label: 'Evenly, every so far' },
  { value: 'len', label: 'Evenly, so many' },
  { value: 'list', label: 'At the radii given' },
];

// Undefined: none of them
const formOf = (value: unknown): Form | undefined => {
  if (Array.isArray(value)) return 'list';
  if (!isObject(value)) return undefined;
  return 'len' in value ? 'len' : 'sep';
};

const isPositive = (value: number) => Number.isFinite(value) && value > 0;
const isCount = (value: number) => Number.isInteger(value) && value >= 2;

// How radii are given, as {max, sep}, {max, len} or a list of them, and where they
// are, marks along a line. Another form keeps their reach and about their number.
function Radii({
  unit,
  value,
  onChange,
  onRemove,
}: {
  unit: string;
  value: unknown;
  onChange: (value: unknown) => void;
  onRemove?: () => void;
}) {
  const form = formOf(value);
  const radii = ringRadii(value);
  const max = radii.at(-1) ?? 16;
  const options = isObject(value) ? value : {};
  const toForm = (next: Form) => {
    const count = Math.max(radii.length, 2);
    if (next === 'sep') onChange({ max, sep: roundStep(max / (count - 1)) });
    else if (next === 'len') onChange({ max, len: count });
    else onChange(radii);
  };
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
              value={form ?? value}
              options={FORMS}
              onChange={toForm}
            />
            {onRemove && <RemoveButton label={`Remove the ${unit}`} onClick={onRemove} />}
          </>
        }
      />
      {Array.isArray(value) && (
        <Row label="List" unit="″" control={<RadiiText radii={value} onCommit={onChange} />} />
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

// Radii as typed, by commas or spaces: set as the box is left, if each reads as a
// number, and not as they are typed, as a list on the way to another, e.g. a
// shorter one, would resample the values of each ring. One that is saved and is no
// number shows as it is, the box marked.
function RadiiText({ radii, onCommit }: { radii: unknown[]; onCommit: (radii: number[]) => void }) {
  const [text, setText] = useState<string | null>(null);
  const commit = () => {
    const numbers = (text ?? '')
      .split(/[\s,]+/)
      .filter(Boolean)
      .map(Number);
    if (
      text !== null &&
      numbers.length >= 2 &&
      numbers.every(Number.isFinite) &&
      numbers.join() !== radii.join()
    )
      onCommit(numbers);
    setText(null);
  };
  return (
    <TextLines
      value={text ?? radii.map(savedText).join(', ')}
      invalid={text === null && !radii.every((radius) => typeof radius === 'number')}
      rows={2}
      onChange={(event) => setText(event.currentTarget.value)}
      onBlur={commit}
      aria-label="The radii (arcsec)"
      spellCheck={false}
    />
  );
}
