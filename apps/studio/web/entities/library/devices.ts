// The devices of the server's machine that can evaluate models: the processor and the graphics
// cards (see the server's /devices). Each device has the driver of the library that uses it, e.g.
// {type: host} or {type: cuda, device: 1}. The device that was chosen last for a fit is remembered,
// and a new fit starts with it.
import type { Device } from '@/shared/api/contract';
import { usePreference } from '@/shared/api/preferences';
import { isObject, type Options } from '@/shared/lib/options';

// The preference with the driver that was chosen last for a fit; not set before the first choice
export const FIT_DRIVER = 'fit_driver';

export function useLastFitDriver(): Options | null {
  return usePreference<Options | null>(FIT_DRIVER, isDriver, null);
}

export function isDriver(value: unknown): value is Options {
  return isObject(value) && (value.type === 'host' || value.type === 'cuda');
}

// The device that a driver uses; undefined if this machine does not have it
export function deviceOf(devices: Device[], driver: Options): Device | undefined {
  // A driver without a number uses the first card
  const number = (options: Options) => options.device ?? 0;
  return devices.find(
    (device) =>
      device.driver.type === driver.type &&
      (driver.type === 'host' || number(device.driver) === number(driver)),
  );
}

// The short name of a device, e.g. 'RTX 2000 Ada' for 'NVIDIA RTX 2000 Ada Generation Laptop GPU'.
// If there are several cards, the number of the card is added.
export function deviceName(device: Device, devices: Device[]): string {
  const name = device.name.replace(/^NVIDIA | Generation\b| Laptop GPU\b/g, '');
  const cards = devices.filter(({ driver }) => driver.type === 'cuda');
  return device.driver.type === 'cuda' && cards.length > 1
    ? `${name} · card ${device.driver.device}`
    : name;
}

// The memory of a graphics card and how much of it is free, e.g. '7.0 of 8.0 GB free'; undefined
// for the processor
export function memoryText({ memory }: Device): string | undefined {
  const size = (bytes: number) => (bytes / 2 ** 30).toFixed(1);
  if (memory === null) return undefined;
  const { total, free } = memory;
  return free === null ? `${size(total)} GB` : `${size(free)} of ${size(total)} GB free`;
}

// Why a recipe cannot run on this machine, because its graphics card is missing; null if it can run
export function deviceRefusal(setup: Options, devices: Device[] | undefined): string | null {
  const { driver } = setup;
  if (devices === undefined || !isDriver(driver) || deviceOf(devices, driver)) return null;
  return devices.length === 1
    ? 'This machine has no graphics card that can be used'
    : `This machine has no graphics card ${String(driver.device ?? 0)}`;
}
