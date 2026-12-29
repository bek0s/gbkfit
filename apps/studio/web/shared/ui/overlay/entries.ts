import type { ReactNode } from 'react';

// What a menu holds: actions, the headings of groups of them, lines between
// groups, and submenus, whose entries open at the side of their label.
export type MenuEntry =
  | MenuAction
  | { line: true }
  // A heading, whose tone, a CSS colour, its filter takes in a menu that is
  // searched by section
  | { section: string; tone?: string }
  | { label: string; entries: MenuEntry[] };

export interface MenuAction {
  label: string;
  onClick: () => void;
  // The one in use
  current?: boolean;
  // Before its label, and after it at the end of the item, e.g. a swatch
  icon?: ReactNode;
  picture?: ReactNode;
  // What it is, under its label, or why it is disabled
  description?: string;
  disabled?: boolean;
  // Takes it off a list that the user can shorten, e.g. of what was opened
  // last: by a × under the mouse, or the Delete key
  onRemove?: () => void;
  removeLabel?: string;
}
