import { useState } from 'react';
import { withinBounds } from '@/entities/library/schema';
import { significant } from '@/shared/lib/format';
import { Boxes, BoxPair, LinkButton } from '@/shared/ui/field/Boxes';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import type { InputProps } from '../option';

// Pairs of the sky that usually have equal x and y: the number of pixels, their size, and the field
// of view. The boxes of these pairs can be linked. Coordinates, e.g. a reference pixel, are not
// linked.
const LINKED = ['size', 'step', 'fov'];

// A box for each of a few axes. A number is set when the user leaves its box.
//
// If no number is given, the first one that the user types is set for all axes. A box that is
// emptied takes its default. The option is removed if it has no default, or if all numbers are the
// defaults. If something else provides the option, e.g. the data, only the first box says so.
//
// The two boxes of a pair can be linked: a number typed in one then sets both. The link is not
// saved. It is on at first if the numbers are equal or not given, and goes off when they differ,
// e.g. after a copy from a dataset.
export function AxesInput({
  option: { name, title, fallback, source },
  reading: { takes, count, hasOneForAll },
  value,
  onChange,
}: InputProps<'axes'>) {
  const of = (values: unknown) => (k: number) => {
    const at: unknown = Array.isArray(values) ? values[k] : values;
    return typeof at === 'number' ? at : undefined;
  };
  const [at, byDefault] = [of(value), of(fallback)];
  const all = (each: (k: number) => number | undefined) =>
    Array.from({ length: count }, (_, k) => each(k));
  const isEqual = at(0) === at(1);
  const [isLinked, setLinked] = useState(isEqual);
  if (isLinked && !isEqual) setLinked(false);
  const canLink = hasOneForAll && count === 2 && LINKED.includes(name);
  const isTied = canLink && isLinked;
  const set = (k: number, next: number) =>
    onChange(all((i) => (i === k || isTied ? next : (at(i) ?? byDefault(i) ?? next))));
  const clear = (k: number) => {
    if (value === undefined || value === null) return;
    const rest = all((i) => (i === k || isTied ? byDefault(i) : at(i)));
    const isDefault = rest.every((each, i) => each === byDefault(i));
    onChange(rest.includes(undefined) || isDefault ? undefined : rest);
  };
  const link = () => {
    setLinked(!isLinked);
    const x = at(0) ?? byDefault(0) ?? at(1);
    if (!isLinked && x !== undefined && !isEqual) onChange([x, x]);
  };
  const box = (k: number) => {
    const given = byDefault(k);
    return (
      <NumberInput
        key={k}
        value={at(k)}
        label={`${title}: ${count === 2 ? ['x', 'y'][k] : `axis ${k + 1}`}`}
        placeholder={source ?? (given === undefined ? 'none' : significant(given, 6))}
        valid={(typed) => withinBounds(typed, takes)}
        settled
        onChange={(next) => set(k, next)}
        onClear={() => clear(k)}
      />
    );
  };
  const isOne = source !== undefined;
  if (count !== 2)
    return <Boxes single={isOne}>{Array.from({ length: count }, (_, k) => box(k))}</Boxes>;
  const both = `the x and y of ${title.toLowerCase()}`;
  return (
    <BoxPair
      single={isOne}
      between={
        canLink && (
          <LinkButton
            linked={isTied}
            label={isTied ? `Set ${both} apart` : `Link ${both}`}
            title={
              isTied
                ? 'Linked: one value for x and y. Click to set them apart'
                : 'Apart: x and y each its own. Click to link them (y takes x)'
            }
            onClick={link}
          />
        )
      }
    >
      {box(0)}
      {box(1)}
    </BoxPair>
  );
}
