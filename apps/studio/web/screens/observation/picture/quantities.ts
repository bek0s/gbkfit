// What the maps of the picture of an observation show
export type Quantity = 'intensity' | 'velocity' | 'dispersion';

export const QUANTITIES: { value: Quantity; label: string }[] = [
  { value: 'intensity', label: 'Intensity' },
  { value: 'velocity', label: 'Velocity' },
  { value: 'dispersion', label: 'Dispersion' },
];
