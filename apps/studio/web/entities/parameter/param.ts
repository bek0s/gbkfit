// The parameters of a galaxy, as the library describes them, and their properties, as a params
// piece has them. The key of a property is the name of a parameter, or the name with a subscript,
// e.g. 'disk_posa[0]'. The value of a property can be:
// - a number: the parameter is fixed, with the same value for all its elements
// - a list: each element has its own value or property
// - a string: the parameter is tied to an expression
// - a dict {value, min, max, ...}: the parameter is free. A key that starts with '*' has a list
// with an item for each element.
// - null: a transform sets the parameter
import type { Parameter } from '@/shared/api/contract';
import type { Path } from '@/shared/lib/options';

// A parameter as the library describes it. Its owner is the path of the option that makes it, e.g.
// ['components', 0, 'vptraits', 1] for a trait or ['components', 0] for the component itself.
export type Param = Parameter;

export type Properties = Record<string, unknown>;

// The path of the value of a parameter, for its problems. It starts with the path of the owner. So
// the part of the model that has the parameter shows them while the row of the parameter is folded.
export const valuePath = ({ owner, name }: Pick<Param, 'owner' | 'name'>): Path => [
  ...owner,
  'properties',
  name,
];

// The name of the parameter that a key belongs to, e.g. 'disk_posa' for 'disk_posa[0:3]'
export function keyName(key: string): string {
  const at = key.indexOf('[');
  return (at < 0 ? key : key.slice(0, at)).trim();
}
