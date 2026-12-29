// A value that a field cannot read, e.g. 'abc' for a number, as its file has it: the field
// shows it, marked, until another is chosen or typed
export const savedText = (value: unknown): string =>
  typeof value === 'string' ? value : JSON.stringify(value);
