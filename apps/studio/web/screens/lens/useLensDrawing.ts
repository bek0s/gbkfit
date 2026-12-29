import { useDebouncedValue } from '@mantine/hooks';
import { useEffect, useMemo, useState } from 'react';
import type { Source } from '@/entities/lens/deflection';
import { pieceName, piecesOf } from '@/entities/lens/pieces';
import type { Options } from '@/entities/library/schema';
import type { LensParamInfo } from '@/shared/api/contract';
import { useLensView, type LensFrame, type LensView } from '@/shared/api/queries';
import { nextField } from '@/shared/lib/sky';
import { useLast } from '@/shared/lib/useLast';
import type { PictureNote } from './picture/LensPicture';

const SETTLE_MS = 80;

// How far the picture reaches until the field is fitted, arcsec
const REACH = 3;

// What the picture of a lens draws: the lens without its hidden pieces, at the values of
// its parameters, over a field that is fitted to it as the screen opens and then kept as
// it is edited, until it is zoomed or fitted again
export function useLensDrawing({
  project,
  pieces,
  described,
  isFailing,
  properties,
  hidden,
}: {
  project: string;
  pieces: Options[];
  // The lens as the library describes it; undefined: with an error, or not yet
  described: { of: Options; parameters: LensParamInfo[] } | undefined;
  // Whether it has an error, as last described
  isFailing: boolean;
  properties: Options;
  // The names of its pieces that are hidden
  hidden: Set<string>;
}) {
  // null: until the server fits one
  const [frame, setFrame] = useState<LensFrame | null>(null);
  const [source, setSource] = useState<Source>({ x: 0.1, y: 0.05, size: 0.1 });

  // Without a piece to show, the picture is of the source as it is, which needs no server
  const isBare =
    pieces.length === 0 || (!isFailing && pieces.every((piece) => hidden.has(pieceName(piece))));
  const bare = useMemo(() => (isBare ? bareView(frame) : undefined), [isBare, frame]);
  const shown = useMemo(() => {
    if (!described || isBare) return null;
    const { of, parameters } = described;
    return {
      lens: of,
      values: Object.fromEntries(
        parameters.map((param) => [
          param.name,
          param.name in properties ? properties[param.name] : param.default,
        ]),
      ),
      hidden: piecesOf(of).flatMap((piece, i) => (hidden.has(pieceName(piece)) ? [i] : [])),
    };
  }, [described, isBare, properties, hidden]);
  const [asked] = useDebouncedValue(shown, SETTLE_MS);
  const { data, isError, error } = useLensView(
    project,
    asked?.lens,
    asked?.values ?? {},
    frame,
    asked?.hidden ?? [],
  );
  // The last one stays while the next comes, and while the lens cannot be drawn
  const view = useLast(bare ?? (asked && !isError ? data : undefined));

  // The field fitted is kept, and the source is brought into its source plane
  const fitted = frame === null && data ? data : null;
  useEffect(() => {
    if (!fitted) return;
    const { half } = fitted;
    const [cx, cy] = fitted.centre;
    setFrame({ half, centre: [cx, cy] });
    setSource((now) =>
      Math.abs(now.x - cx) < half / 2 && Math.abs(now.y - cy) < half / 2
        ? now
        : { ...now, x: cx + half / 30, y: cy + half / 60 },
    );
  }, [fitted]);

  const note = (): PictureNote | null => {
    if (pieces.length === 0) return { text: 'No pieces: the source as it is', isBad: false };
    if (isFailing) return { text: 'The lens has an error', isBad: true };
    if (isBare) return { text: 'Every piece hidden: the source as it is', isBad: false };
    if (isError) return { text: error.message, isBad: true };
    if (view && view.left_out.length > 0)
      return {
        text: `Not drawn: ${view.left_out.join(', ')}, the mass of a galaxy`,
        isBad: false,
      };
    return null;
  };
  return {
    view,
    note: note(),
    source,
    setSource,
    // How far it reaches from the origin, arcsec
    reach: frame
      ? frame.half + Math.max(Math.abs(frame.centre[0]), Math.abs(frame.centre[1]))
      : REACH,
    zoom: (isWider: boolean) => {
      const now = frame ?? view;
      if (now)
        setFrame({
          half: nextField(2 * now.half, isWider) / 2,
          centre: [now.centre[0], now.centre[1]],
        });
    },
    fit: () => setFrame(null),
  };
}

// The view of no lens: the source as it is, by default over 4 arcsec about the origin
function bareView(frame: LensFrame | null): LensView {
  const { half, centre } = frame ?? { half: 2, centre: [0, 0] };
  return {
    half,
    centre,
    source_redshift: null,
    size: 2,
    alpha_x: [0, 0, 0, 0],
    alpha_y: [0, 0, 0, 0],
    critical: [],
    caustics: [],
    left_out: [],
  };
}
