// Parameters for tests, with nothing said of them but what a test gives.
import type { Path } from '@/entities/library/schema';
import type { Param } from './param';

// The range of a parameter that can have any value
export const whole = { min: null, max: null, is_min_exclusive: false, is_max_exclusive: false };

export const param = (name: string, owner: Path, size = 1, extra: Partial<Param> = {}): Param => ({
  name,
  title: null,
  description: null,
  size,
  default: 1,
  unit: null,
  valid_range: whole,
  period: null,
  owner,
  ...extra,
});
