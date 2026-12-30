import { describe, expect, it } from 'vitest';
import type { Device } from '@/shared/api/contract';
import { deviceName, deviceOf, memoryText } from './devices';

const processor: Device = {
  driver: { type: 'host' },
  name: 'Processor',
  memory: null,
  is_default: false,
};
const card = (device: number, free: number | null): Device => ({
  driver: { type: 'cuda', device },
  name: 'NVIDIA RTX 2000 Ada Generation Laptop GPU',
  memory: { total: 8 * 2 ** 30, free },
  is_default: device === 0,
});

describe('the devices of a machine', () => {
  it('are found by the driver that uses them', () => {
    const devices = [processor, card(0, null), card(1, null)];
    expect(deviceOf(devices, { type: 'host' })).toBe(processor);
    expect(deviceOf(devices, { type: 'cuda', device: 1 })).toBe(devices[2]);
    expect(deviceOf(devices, { type: 'cuda' })).toBe(devices[1]);
    expect(deviceOf([processor], { type: 'cuda', device: 0 })).toBeUndefined();
  });

  it('are numbered if there are several cards, and say their free memory', () => {
    const [first, second] = [card(0, 7 * 2 ** 30), card(1, null)];
    expect(deviceName(first, [processor, first])).toBe('RTX 2000 Ada');
    expect(deviceName(second, [processor, first, second])).toBe('RTX 2000 Ada · card 1');
    expect(memoryText(first)).toBe('7.0 of 8.0 GB free');
    expect(memoryText(second)).toBe('8.0 GB');
    expect(memoryText(processor)).toBeUndefined();
  });
});
