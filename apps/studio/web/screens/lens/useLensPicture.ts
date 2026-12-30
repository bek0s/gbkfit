import { useEffect, useMemo, useState } from 'react';
import type { Source } from '@/entities/lens/deflection';
import type { DescribedLens } from '@/entities/lens/params';
import { pieceName, piecesOf } from '@/entities/lens/pieces';
import { useLensDrawing, type LensDrawing } from '@/entities/lens/queries';
import { errorText, valueProblems } from '@/entities/parameter/errorText';
import type { Param } from '@/entities/parameter/param';
import type { Point } from '@/shared/api/contract';
import type { Options } from '@/shared/lib/options';
import { nextField } from '@/shared/lib/sky';
import { useLast, useLastAnswer } from '@/shared/lib/useLast';
import type { PictureNote } from '@/shared/ui/view/FigureTitle';

// The number of points along each side of the field at which the server evaluates the lens
const SIZE = 96;

// The field of the picture: its half-width and its centre (arcsec)
interface Frame {
  half: number;
  centre: Point;
}

const NO_PARAMS: Param[] = [];

// How far the picture reaches before the server has fitted the field (arcsec)
const REACH = 3;

// The state of the picture of a lens, which shows the lens without its hidden pieces. The server
// fits the field to the lens when the screen opens. The field then stays the same during edits,
// until the user zooms or fits it again.
export function useLensPicture({
  project,
  pieces,
  described,
  isFailing,
  properties,
  hidden,
}: {
  project: string;
  pieces: Options[];
  // The description of the lens; undefined if the lens has an error or is not described yet
  described: DescribedLens | undefined;
  // Whether the lens had an error in the last description
  isFailing: boolean;
  properties: Options;
  // The names of the hidden pieces
  hidden: ReadonlySet<string>;
}) {
  // null until the server has fitted the field
  const [frame, setFrame] = useState<Frame | null>(null);
  const [source, setSource] = useState<Source>({ x: 0.1, y: 0.05, size: 0.1 });

  // If no piece is shown, the picture has the source without a lens. The server is not needed for
  // this.
  const isBare =
    pieces.length === 0 || (!isFailing && pieces.every((piece) => hidden.has(pieceName(piece))));
  const bare = useMemo(() => (isBare ? bareView(frame) : undefined), [isBare, frame]);
  const shown = useMemo(() => {
    if (!described || isBare) return null;
    const { of, parameters } = described;
    return {
      content: of,
      values: Object.fromEntries(
        parameters.map((param) => [
          param.name,
          param.name in properties ? properties[param.name] : param.default,
        ]),
      ),
      hidden: piecesOf(of).flatMap((piece, i) => (hidden.has(pieceName(piece)) ? [i] : [])),
    };
  }, [described, isBare, properties, hidden]);
  const drawing = useLensDrawing(
    shown && {
      project,
      ...shown,
      size: SIZE,
      ...(frame && { half_width: frame.half, centre: frame.centre }),
    },
  );
  // The last drawing stays until the next one arrives, and while the lens cannot be drawn
  const { data: last, error } = useLastAnswer(drawing);
  const view = useLast(bare ?? (shown ? last : undefined));
  const parameters = useLast(described?.parameters) ?? NO_PARAMS;
  const problems = useMemo(() => valueProblems(error, parameters), [error, parameters]);

  // Keeps the fitted field, and moves the source into the new source plane if it is outside
  const fitted = frame === null && drawing.data ? drawing.data : null;
  useEffect(() => {
    if (!fitted) return;
    const { half_width: half, centre } = fitted;
    const [cx, cy] = centre;
    setFrame({ half, centre });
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
    if (error) return { text: errorText(error, parameters), isBad: true };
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
    // The values with which the lens cannot be drawn
    problems,
    isLate: shown !== null && drawing.isLate,
    source,
    setSource,
    // How far the picture reaches from the origin (arcsec)
    reach: frame
      ? frame.half + Math.max(Math.abs(frame.centre[0]), Math.abs(frame.centre[1]))
      : REACH,
    zoom: (isWider: boolean) => {
      if (!view) return;
      const { half, centre } = frame ?? { half: view.half_width, centre: view.centre };
      setFrame({ half: nextField(2 * half, isWider) / 2, centre });
    },
    fit: () => setFrame(null),
  };
}

// The view without a lens, which has no deflection. The default field is 4 arcsec around the
// origin.
function bareView(frame: Frame | null): LensDrawing {
  const { half, centre } = frame ?? { half: 2, centre: [0, 0] };
  return {
    half_width: half,
    centre,
    source_redshift: null,
    size: 2,
    alphaX: [0, 0, 0, 0],
    alphaY: [0, 0, 0, 0],
    critical: [],
    caustics: [],
    left_out: [],
  };
}
