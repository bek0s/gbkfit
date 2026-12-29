// The devices of the machine of the server that evaluate models (its
// processor and its graphics cards; see the server's /devices), each by
// the driver of the library that uses it ({type: host}, {type: cuda,
// device: 1}): their names, as the menus that choose one say them (of a
// fit, see DeviceMenu; of the pictures of the Studio, see Settings), and
// the one chosen last for a fit, which a new fit starts with.
import { usePreference } from '@/shared/api/preferences';
import type { useDevices } from '@/shared/api/queries';
import { isObject, type Options } from './schema';

export type Device = NonNullable<ReturnType<typeof useDevices>['data']>[number];

// The driver of the last choice of a device for a fit (none yet: null)
export const FIT_DRIVER = 'fit_driver';

export function useLastFitDriver(): Options | null {
  return usePreference<Options | null>(FIT_DRIVER, isDriver, null);
}

export function isDriver(value: unknown): value is Options {
  return isObject(value) && (value.type === 'host' || value.type === 'cuda');
}

// The device that a driver uses (undefined: this machine has it not)
export function deviceOf(devices: Device[], driver: Options): Device | undefined {
  // (a card not numbered is the first)
  const number = (options: Options) => options.device ?? 0;
  return devices.find(
    (device) =>
      device.driver.type === driver.type &&
      (driver.type === 'host' || number(device.driver) === number(driver)),
  );
}

// The name of a device in short (e.g. 'RTX 2000 Ada' of 'NVIDIA RTX 2000
// Ada Generation Laptop GPU'), and its number, of one of several cards
export function deviceName(device: Device, devices: Device[]): string {
  const name = device.name.replace(/^NVIDIA | Generation\b| Laptop GPU\b/g, '');
  const cards = devices.filter((other) => other.driver.type === device.driver.type);
  return cards.length > 1 ? `${name} · card ${String(device.driver.device)}` : name;
}

// The memory of a graphics card, and how much of it is free (e.g.
// '7.0 of 8.0 GB free'; none of the processor)
export function memoryText({ memory, free }: Device): string | undefined {
  const size = (bytes: number) => (bytes / 2 ** 30).toFixed(1);
  if (memory === null) return undefined;
  return free === null ? `${size(memory)} GB` : `${size(free)} of ${size(memory)} GB free`;
}
