// The quantities that the maps of the picture can show
export type SeenQuantity = 'intensity' | 'velocity' | 'dispersion';

export const QUANTITIES: { value: SeenQuantity; label: string }[] = [
  { value: 'intensity', label: 'Intensity' },
  { value: 'velocity', label: 'Velocity' },
  { value: 'dispersion', label: 'Dispersion' },
];
