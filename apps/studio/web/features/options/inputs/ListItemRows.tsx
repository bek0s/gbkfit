import { Fragment, type ReactNode } from 'react';
import { inSentence, singularOf } from '@/shared/lib/format';
import { asList, type Options } from '@/shared/lib/options';
import { Button } from '@/shared/ui/button/Button';
import { IconButton } from '@/shared/ui/button/IconButton';
import { RemoveSign } from '@/shared/ui/icons/signs';
import type { Option } from '../option';
import { OptionGroup } from '../OptionLine';

export interface ListItem {
  // As an option, titled by what it is and its number in the list, e.g. 'PSF 1'
  option: Option;
  value: Options;
  onChange: (value: unknown) => void;
  onRemove: () => void;
}

// The items of a list of options, or the one that is alone, which the library
// names without a number, under the title of the list; and what adds one
export function ListItemRows({
  option,
  value,
  onChange,
  start,
  children,
}: {
  option: Option;
  value: unknown;
  onChange: (value: unknown) => void;
  // What a new one starts as
  start: () => Options;
  children: (item: ListItem) => ReactNode;
}) {
  const items = asList(value);
  const one = singularOf(option.title);
  const set = (next: unknown[]) => onChange(next.length ? next : undefined);
  return (
    <OptionGroup option={option}>
      {items.map((item, i) => {
        const title = `${one} ${i + 1}`;
        return (
          <Fragment key={i}>
            {children({
              option: {
                name: String(i),
                title,
                problemLabel: title,
                path: Array.isArray(value) ? [...option.path, i] : option.path,
                isRequired: true,
                fallback: undefined,
              },
              value: item,
              onChange: (next) => set(items.map((each, k) => (k === i ? next : each))),
              onRemove: () => set(items.filter((_, k) => k !== i)),
            })}
          </Fragment>
        );
      })}
      <Button kind="dashed" onClick={() => set([...items, start()])}>
        + Add {inSentence(one)}
      </Button>
    </OptionGroup>
  );
}

// What removes an item, at the end of its row
export const RemoveItem = ({ label, onClick }: { label: string; onClick: () => void }) => (
  <IconButton size="row" title="Remove it" label={`Remove ${inSentence(label)}`} onClick={onClick}>
    <RemoveSign />
  </IconButton>
);
