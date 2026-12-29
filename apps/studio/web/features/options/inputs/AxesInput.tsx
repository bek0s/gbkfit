import { useEffect, useState } from 'react';
import { withinBounds } from '@/entities/library/schema';
import { significant } from '@/shared/lib/format';
import { Boxes, LinkButton, Pair } from '@/shared/ui/field/Boxes';
import { NumberInput } from '@/shared/ui/field/NumberInput';
import type { InputProps } from '../option';

// The pairs of the sky whose x and y are linked, one value typed setting both:
// the number and the size of pixels, a field of view; not those of coordinates,
// e.g. a reference pixel
const LINKED = ['size', 'step', 'fov'];

// A number for each of a few axes, a box each, set as it is left. One typed
// while none is given is that of every box; one cleared takes its default, and
// the option goes if it has none, or if all are then at theirs. While something
// else gives the option, the first box alone says so.
// The two of a pair can be linked: one typed then sets both. The link is not
// saved: it is there as they are equal or not given, and goes as they come to
// differ, e.g. copied from a dataset.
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
  useEffect(() => {
    if (!isEqual) setLinked(false);
  }, [isEqual]);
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
    const x = at(0);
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
    <Pair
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
    </Pair>
  );
}
