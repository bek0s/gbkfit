// Where a fit runs (its section driver; see the devices of the machine of
// the server), beside its Run: the processor, which a recipe without a
// driver uses, or a graphics card, with its free memory. What is chosen is
// kept in the recipe, and new fits start with it. A recipe that names
// several drivers (its section drivers) says itself which piece uses which.
import type { Options } from '@/entities/fit/recipe';
import {
  deviceName,
  deviceOf,
  FIT_DRIVER,
  isDriver,
  memoryText,
  type Device,
} from '@/entities/library/devices';
import { setPreference } from '@/shared/api/preferences';
import { useDevices } from '@/shared/api/queries';
import { Button } from '@/shared/ui/button/buttons';
import { Caret } from '@/shared/ui/icons/signs';
import { DropMenu } from '@/shared/ui/overlay/overlays';

const PROCESSOR: Options = { type: 'host' };

// Why a recipe cannot run on the machine: a card it has not (null: it can)
export function deviceRefusal(setup: Options, devices: Device[] | undefined): string | null {
  const { driver } = setup;
  if (devices === undefined || !isDriver(driver) || deviceOf(devices, driver)) return null;
  return devices.length === 1
    ? 'This machine has no graphics card that can be used'
    : `This machine has no graphics card ${String(driver.device ?? 0)}`;
}

export function DeviceMenu({
  setup,
  onChange,
}: {
  setup: Options;
  onChange: (driver: Options) => void;
}) {
  const devices = useDevices().data;
  if (devices === undefined) return null;
  if (
    isDriver(setup.driver) === false &&
    (setup.driver !== undefined || setup.drivers !== undefined)
  ) {
    return (
      <Button disabled title="Its file names the drivers of its pieces (its section drivers)">
        As its file says
      </Button>
    );
  }
  const driver = isDriver(setup.driver) ? setup.driver : PROCESSOR;
  const chosen = deviceOf(devices, driver);
  const refusal = deviceRefusal(setup, devices);
  const choose = (device: Device) => {
    setPreference(FIT_DRIVER, device.driver);
    if (device !== chosen) onChange(device.driver);
  };
  return (
    <DropMenu
      label="Where the fit runs"
      at="end"
      entries={devices.map((device) => ({
        label: deviceName(device, devices),
        description: memoryText(device),
        current: device === chosen,
        onClick: () => choose(device),
      }))}
      target={
        <Button
          right={<Caret />}
          title={refusal ?? 'Where the fit runs'}
          data-bad={refusal !== null || undefined}
          data-device
        >
          {chosen ? deviceName(chosen, devices) : `No card ${String(driver.device ?? 0)}`}
        </Button>
      }
    />
  );
}
