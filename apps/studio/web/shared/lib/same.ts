import { hashKey } from '@tanstack/react-query';

// Whether two values are equal as JSON. The order of the keys does not matter.
export const isSame = (a: unknown, b: unknown) => hashKey([a]) === hashKey([b]);
