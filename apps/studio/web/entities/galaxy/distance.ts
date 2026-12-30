import type { Param, Properties } from '@/entities/parameter/param';
import { settingOf, type Setting } from '@/entities/parameter/setting';
import type { GalaxyDescription } from './edited';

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

// The length of 1 arcsec at the distance of a galaxy (kpc). It is computed from the parameter of
// the distance: D times pi / 648000. If there is no such parameter, the library's value is used,
// e.g. for a distance that comes from the redshift.
export function kpcPerArcsecOf({
  params,
  properties,
  kpcPerArcsec,
}: Omit<GalaxyDescription, 'options'> & { properties: Properties }): number | null {
  const distance = distanceOf(params, properties);
  if (distance === null) return kpcPerArcsec;
  const { mpc } = distance;
  return mpc !== null && mpc > 0 ? (mpc * 1000 * Math.PI) / 648000 : null;
}
