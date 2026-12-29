// What the library says of a lens, and what a lens makes of a source behind it.
import { skipToken, useQueryClient } from '@tanstack/react-query';
import { useDescribed } from '@/entities/piece/described';
import { arrayIn, call, type Frame, type Header } from '@/shared/api/client';
import type { Draft, LensRequest, LensView } from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';
import { useLiveQuery } from '@/shared/api/live';

export const useLensDescription = (lens: Draft | null) =>
  useDescribed(draftQuery('/descriptions/lens', lens));

/** A lens over a field: its deflection on a grid of size by size points, the first at
    the lowest x and y, and its lines. */
export interface LensDrawing extends Omit<LensView, keyof Header> {
  alphaX: ArrayLike<number>;
  alphaY: ArrayLike<number>;
  size: number;
}

/**
 * A lens at the values of its parameters. Without a field, it is over one that the
 * server fits to it. While the next is drawn there is none.
 */
export function useLensDrawing(asked: LensRequest | null) {
  const client = useQueryClient();
  const isFitted = asked?.half_width === undefined;
  return useLiveQuery(
    {
      ...draftQuery('/renders/lens', asked),
      placeholderData: undefined,
      queryFn: asked
        ? async ({ signal }) => {
            const drawn = await call('post', '/renders/lens', { body: asked, signal });
            // What the field that was fitted gives, which is asked for next
            const { half_width, centre } = drawn.header;
            const { queryKey } = draftQuery('/renders/lens', { ...asked, half_width, centre });
            client.setQueryData(queryKey, drawn);
            return drawn;
          }
        : skipToken,
      select: drawingOf,
    },
    isFitted ? 'a field fitted' : 'a field given',
  );
}

function drawingOf(drawn: Frame<LensView>): LensDrawing {
  const alphaX = arrayIn(drawn, 'alpha_x');
  return {
    ...drawn.header,
    alphaX: alphaX.values,
    alphaY: arrayIn(drawn, 'alpha_y').values,
    size: alphaX.shape[0],
  };
}
