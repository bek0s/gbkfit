import { expect, test } from 'vitest';
import { seesLines, testGalaxy } from './testGalaxy';

test('the test galaxy has the light that the observation sees', () => {
  const observation = (type: string, tracers: string[]) => ({
    properties: {
      type: { const: type },
      tracer: { anyOf: tracers.map((tracer) => ({ $ref: `#/$defs/tracer.${tracer}` })) },
    },
  });
  const tracer = (type: string) => ({ properties: { type: { const: type } } });
  const defs = {
    observation: {
      oneOf: [{ $ref: '#/$defs/observation.cube' }, { $ref: '#/$defs/observation.image' }],
    },
    'observation.cube': observation('pixel_spectra', ['lines', 'losvd']),
    'observation.image': observation('pixel_brightness', ['continuum', 'lines']),
    'tracer.lines': tracer('lines'),
    'tracer.losvd': tracer('losvd'),
    'tracer.continuum': tracer('continuum'),
  };
  expect(seesLines({ type: 'pixel_spectra' }, defs)).toBe(true);
  expect(seesLines({ type: 'pixel_spectra', tracer: { type: 'losvd' } }, defs)).toBe(false);
  expect(seesLines({ type: 'pixel_brightness' }, defs)).toBe(false);
  expect(seesLines({ type: 'pixel_brightness', tracer: 'lines' }, defs)).toBe(true);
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
