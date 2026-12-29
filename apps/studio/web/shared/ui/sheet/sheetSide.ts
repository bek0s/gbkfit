import { setPreference, usePreference } from '@/shared/api/preferences';

export type SheetSide = 'left' | 'right';

const isSide = (value: unknown): value is SheetSide => value === 'left' || value === 'right';

// The side of the sheets, as the user prefers it
export const useSheetSide = (): SheetSide => usePreference('sheet-side', isSide, 'left');

export const setSheetSide = (side: SheetSide): void => setPreference('sheet-side', side);
