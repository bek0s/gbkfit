// The devices of the machine of the server that evaluate models (its
// processor and its graphics cards; see the server's /devices), each by
// the driver of the library that uses it ({type: host}, {type: cuda,
// device: 1}): their names, as the menus that choose one say them (of a
// fit, see DeviceMenu; of the pictures of the Studio, see Settings), and
// the one chosen last for a fit, which a new fit starts with.
import type { Device } from '@/shared/api/contract';
import { usePreference } from '@/shared/api/preferences';
import { isObject, type Options } from '@/shared/lib/options';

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
  const cards = devices.filter(({ driver }) => driver.type === 'cuda');
  return device.driver.type === 'cuda' && cards.length > 1
    ? `${name} · card ${device.driver.device}`
    : name;
}

// The memory of a graphics card, and how much of it is free (e.g.
// '7.0 of 8.0 GB free'; none of the processor)
export function memoryText({ memory }: Device): string | undefined {
  const size = (bytes: number) => (bytes / 2 ** 30).toFixed(1);
  if (memory === null) return undefined;
  const { total, free } = memory;
  return free === null ? `${size(total)} GB` : `${size(free)} of ${size(total)} GB free`;
}

// Why a recipe cannot run on the machine: a card that it has not; null: it can
export function deviceRefusal(setup: Options, devices: Device[] | undefined): string | null {
  const { driver } = setup;
  if (devices === undefined || !isDriver(driver) || deviceOf(devices, driver)) return null;
  return devices.length === 1
    ? 'This machine has no graphics card that can be used'
    : `This machine has no graphics card ${String(driver.device ?? 0)}`;
}
