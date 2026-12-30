import { expect, test } from 'vitest';
import type { Path } from '@/shared/lib/options';
import { shortName } from './owners';
import { param } from './testParam';

test('short names drop the prefixes of their owners', () => {
  const own = (name: string, key: string, owner: Path) => param(name, owner, 1, { key });
  const options = {
    components: [{ name: 'disk', vptraits: [{}, {}, { name: 'fast' }] }],
    mass: [{ name: 'halo' }],
  };
  const params = [
    own('disk_vpt2_rt', 'vpt2_rt', ['components', 0, 'vptraits', 1]),
    own('disk_vpt2_vt', 'vpt2_vt', ['components', 0, 'vptraits', 1]),
    own('disk_vpt_fast_vt', 'vpt_fast_vt', ['components', 0, 'vptraits', 2]),
    own('disk_posa', 'posa', ['components', 0]),
    own('disk_nii6583_ratio', 'nii6583_ratio', ['components', 0, 'lines', 1]),
    own('mass_halo_log_m', 'log_m', ['mass', 0]),
  ];
  expect(params.map((p) => shortName(p, options, params))).toEqual([
    'rt',
    'vt',
    'vt',
    'posa',
    'nii6583 ratio',
    'log_m',
  ]);
});
