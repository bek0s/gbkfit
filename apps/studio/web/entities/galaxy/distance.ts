import type { Param, Properties } from '@/entities/parameter/param';
import { settingOf, type Setting } from '@/entities/parameter/setting';
import type { GalaxyDescription } from './edited';

// The distance of a galaxy by its parameter, if it has one: what sets it, and its
// value in Mpc, if it is in Mpc and known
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

// The length of an arcsec at the distance of a galaxy (kpc): D times pi / 648000
// for its parameter of distance, else as the library gives it, e.g. of a distance
// from the redshift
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
