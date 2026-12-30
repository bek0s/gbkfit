// Parameters for tests. Everything that a test does not give is empty.
import type { Path } from '@/shared/lib/options';
import type { Param } from './param';

// The valid range of a parameter that can have any value
export const whole = { min: null, max: null, is_min_exclusive: false, is_max_exclusive: false };

export const param = (name: string, owner: Path, size = 1, extra: Partial<Param> = {}): Param => ({
  name,
  key: name,
  title: null,
  description: null,
  size,
  default: 1,
  unit: null,
  valid_range: whole,
  period: null,
  owner,
  radii: null,
  ...extra,
});
