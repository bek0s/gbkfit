import type { ComponentProps, ComponentPropsWithRef } from 'react';
import { Button } from '../button/Button';
import type { MenuEntry } from '../overlay/entries';
import { Menu } from '../overlay/Menu';

// A button that adds something, e.g. '+ Add velocity'
export function AddButton({
  what,
  ...rest
}: { what?: string } & Omit<ComponentPropsWithRef<'button'>, 'type' | 'className' | 'children'>) {
  return (
    <Button {...rest} kind="text">
      + Add{what && ` ${what}`}
    </Button>
  );
}

// A button that opens a menu of the parts that can be added
export function AddMenu({
  label,
  entries,
  width = 300,
  search,
}: {
  label: string;
  entries: MenuEntry[];
  width?: number;
  search?: ComponentProps<typeof Menu>['search'];
}) {
  return (
    <Menu
      label={label}
      width={width}
      side="end"
      entries={entries}
      search={search}
      target={<AddButton title={label} />}
    />
  );
}

// The entry of an empty menu, which says why nothing can be added
export const nothingToAdd = (label: string): MenuEntry[] => [
  { label, onClick: () => {}, disabled: true },
];
