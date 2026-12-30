// The library's descriptions of PSFs and LSFs, and the server's drawings of them.
import { useQuery } from '@tanstack/react-query';
import { useDescribed } from '@/entities/piece/described';
import { arrayIn, type Frame } from '@/shared/api/client';
import type { Draft, LsfRequest, PsfRequest, PsfView } from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';

export const usePsfDescription = (psf: Draft | null) =>
  useDescribed(draftQuery('/descriptions/psf', psf));

export const useLsfDescription = (lsf: Draft | null) =>
  useDescribed(draftQuery('/descriptions/lsf', lsf));

/** A PSF drawn on pixels: ny rows of nx values, the first row at the bottom. */
export interface PsfDrawing extends PsfView {
  values: Float32Array;
  shape: [ny: number, nx: number];
}

export const usePsfDrawing = (asked: PsfRequest | null) =>
  useQuery({ ...draftQuery('/renders/psf', asked), select: psfDrawingOf });

function psfDrawingOf(drawn: Frame<PsfView>): PsfDrawing {
  const { values, shape } = arrayIn(drawn, 'values');
  return { ...drawn.header, values, shape: [shape[0], shape[1]] };
}

export const useLsfDrawing = (asked: LsfRequest | null) =>
  useQuery(draftQuery('/renders/lsf', asked));
