import { hashKey } from '@tanstack/react-query';

// Whether two values are the same as JSON, whatever the order of their keys
export const isSame = (a: unknown, b: unknown) => hashKey([a]) === hashKey([b]);
