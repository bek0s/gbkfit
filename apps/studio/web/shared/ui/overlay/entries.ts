import type { ReactNode } from 'react';

// An entry of a menu: an action, a heading, a line between two groups, or a submenu that opens
// beside its label
export type MenuEntry =
  | MenuAction
  | { line: true }
  // A heading. A menu that is searched by section gives the button of the section this colour (a
  // CSS colour).
  | { section: string; tone?: string }
  | { label: string; entries: MenuEntry[] };

export interface MenuAction {
  label: string;
  onClick: () => void;
  // Whether this is the current choice
  current?: boolean;
  // Shown before the label, and at the end of the item, e.g. a colour swatch
  icon?: ReactNode;
  picture?: ReactNode;
  // Shown under the label. It says what the action does, or why it is disabled.
  description?: string;
  disabled?: boolean;
  // Removes the item from a list, e.g. from the list of recent projects. The item then has a ×
  // under the pointer, and the Delete key works too.
  onRemove?: () => void;
  removeLabel?: string;
}
