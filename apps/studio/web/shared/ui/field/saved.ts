// The text of a saved value that a field cannot read, e.g. 'abc' for a number. The field shows this
// text, marked, until the user gives another value.
export const savedText = (value: unknown): string =>
  typeof value === 'string' ? value : JSON.stringify(value);
