// The parameters of a galaxy as the library describes them, and their properties as a
// params piece holds them. A property sets the parameter of its key, which is its name, or
// its name and a subscript, e.g. 'disk_posa[0]':
// - a number fixes it, every element of a vector alike;
// - a list gives each element its own;
// - a string ties it to an expression;
// - a dict frees it, {value, min, max, ...}: its keys that start with '*' are lists, of one
//   item per element;
// - null leaves it to a transform.
import type { Parameter } from '@/shared/api/contract';

// Its owner is the path of the option that makes it in its piece: ['components', 0,
// 'vptraits', 1] for a trait, ['components', 0] for the component itself
export type Param = Parameter;

export type Properties = Record<string, unknown>;

// The name of the parameter of a key: 'disk_posa' of 'disk_posa[0:3]'
export function keyName(key: string): string {
  const at = key.indexOf('[');
  return (at < 0 ? key : key.slice(0, at)).trim();
}
