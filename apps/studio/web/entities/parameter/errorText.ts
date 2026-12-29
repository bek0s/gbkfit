import { ApiError } from '@/shared/api/client';
import type { Path } from '@/entities/library/schema';
import { keyName, type Param } from './param';

type Named = Pick<Param, 'name' | 'title'>;

// Why the server could not use the values of some parameters, each called as its field is,
// "Centre (y): unknown name 'abc'"; what is wrong with anything else, as the server says it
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

// The parameter that a path is of: what follows 'properties' in it is a key of a params block
function parameterAt(path: Path): string | null {
  const at = path.indexOf('properties');
  return at < 0 || at === path.length - 1 ? null : keyName(String(path[at + 1]));
}

// By its title, and where others have the same, as those of several disks, by its name too
function calledAmong({ name, title }: Named, params: readonly Named[]): string {
  if (title === null) return name;
  return params.filter((each) => each.title === title).length > 1 ? `${title}, ${name}` : title;
}
