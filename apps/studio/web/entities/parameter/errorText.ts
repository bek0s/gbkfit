import { ApiError } from '@/shared/api/client';
import type { Path } from '@/shared/lib/options';
import { keyName, type Param } from './param';

type Named = Pick<Param, 'name' | 'title'>;

// The message for an error of the server. If the values of some parameters are wrong, each
// parameter is named as its field is, e.g. "Centre (y): unknown name 'abc'". Any other error has
// the message of the server.
export function errorText(error: Error, params: readonly Named[]): string {
  const problems = error instanceof ApiError ? error.info.problems : [];
  const texts = problems.map(({ path, message }) => {
    const name = parameterAt(path);
    const param = params.find((each) => each.name === name);
    return param && `${calledAmong(param, params)}: ${message}`;
  });
  return texts.length > 0 && texts.every((text) => text !== undefined)
    ? texts.join('; ')
    : error.message;
}

// The parameter that a path leads to; null if it leads to none. In the path the name follows
// 'properties'.
function parameterAt(path: Path): string | null {
  const at = path.indexOf('properties');
  return at < 0 || at === path.length - 1 ? null : keyName(String(path[at + 1]));
}

// The title of a parameter. If other parameters have the same title, e.g. in several disks, the
// name is added.
function calledAmong({ name, title }: Named, params: readonly Named[]): string {
  if (title === null) return name;
  return params.filter((each) => each.title === title).length > 1 ? `${title}, ${name}` : title;
}
