import type { Param, Properties } from '@/entities/parameter/param';
import { settingOf, type Setting } from '@/entities/parameter/setting';

// The parameter of the distance of a galaxy and its setting; null if the galaxy has no such
// parameter. `mpc` is the value if it is known and in Mpc, and null otherwise.
export function distanceOf(
  params: Param[],
  properties: Properties,
): { param: Param; setting: Setting; mpc: number | null } | null {
  const param = params.find(({ owner }) => owner.length === 1 && owner[0] === 'distance');
  if (!param) return null;
  const setting = settingOf(properties, param);
  const value = setting.kind === 'fixed' || setting.kind === 'free' ? setting.values[0] : undefined;
  return { param, setting, mpc: param.unit === 'Mpc' ? (value ?? null) : null };
}
