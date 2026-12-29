// The edits of what an item of a dataset is read from.
import type { FileArray, Item, Role } from './dataset';

// What is said of the file of each role, which goes with it and with its array
const UNSAID: Record<Role, Partial<Item>> = {
  data: { unit: '' },
  error: { errorKind: null, errorValue: null },
  mask: { maskKind: null },
};

// An item that reads a role from a file, or from none. A file of errors replaces their
// one value.
export function withFile(item: Item, role: Role, file: FileArray | undefined): Item {
  const { [role]: _gone, ...others } = item.files;
  return { ...item, ...UNSAID[role], files: file ? { ...others, [role]: file } : others };
}

// An item with one error for all its values, as typed, which replaces their file
export function withErrorValue(item: Item, value: string): Item {
  return { ...withFile(item, 'error', undefined), errorValue: value };
}
