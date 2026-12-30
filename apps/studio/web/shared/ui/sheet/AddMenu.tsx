import type { ComponentProps, ComponentPropsWithRef } from 'react';
import { Button } from '../button/Button';
import type { MenuEntry } from '../overlay/entries';
import { Menu } from '../overlay/Menu';

// A button that adds something, in words (e.g. '+ Add', '+ Add velocity')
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

// What adds a part to a section: a menu of what can be added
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

// The entry of such a menu that says why nothing can be added
export const nothingToAdd = (label: string): MenuEntry[] => [
  { label, onClick: () => {}, disabled: true },
];
