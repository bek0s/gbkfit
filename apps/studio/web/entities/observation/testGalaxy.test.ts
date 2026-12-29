import { expect, test } from 'vitest';
import { seesLines, testGalaxy } from './testGalaxy';

test('the test galaxy has the light that the observation sees', () => {
  expect(seesLines({ type: 'pixel_spectra' })).toBe(true);
  expect(seesLines({ type: 'pixel_moments', tracer: { type: 'losvd' } })).toBe(false);
  expect(seesLines({ type: 'pixel_brightness' })).toBe(false);
  expect(seesLines({ type: 'pixel_brightness', tracer: { type: 'lines' } })).toBe(true);
});

test('the test galaxy is placed where it is asked to be', () => {
  const { options, properties } = testGalaxy(
    { inclination: 60, angle: 40, size: 50, rotation: 150 },
    [1083, -741],
    428,
    true,
  );
  expect(properties).toMatchObject({
    disk_xpos: 1083,
    disk_ypos: -741,
    disk_vsys: 428,
    disk_incl: 60,
    disk_posa: 40,
    disk_rpt_s: 50,
    disk_vpt_vt: 150,
  });
  const [disk] = options.components as Record<string, unknown>[];
  expect(disk.type).toBe('line_thin_disk');
  expect(
    testGalaxy({ inclination: 0, angle: 0, size: 1, rotation: 0 }, [0, 0], 0, false).options
      .components,
  ).toMatchObject([{ type: 'continuum_thin_disk' }]);
});
