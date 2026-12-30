// The light of a galaxy in 3D, to look at from any side. It is asked for in steps, first on a
// coarse grid and then on finer ones, so that there is a picture at once and a fine one soon.
import { hashKey, queryOptions, skipToken, useQuery } from '@tanstack/react-query';
import { useState } from 'react';
import { arrayIn, call, type Frame, type Header } from '@/shared/api/client';
import type {
  GalaxyLightRequest,
  LightBox,
  LightImage,
  LightSheet,
  LightVolume,
  GalaxyLight as SentLight,
} from '@/shared/api/contract';
import { draftQuery } from '@/shared/api/drafts';
import { useLiveQuery } from '@/shared/api/live';
import { useLastAnswer, useNewest, type LastAnswer } from '@/shared/lib/useLast';
import { useSettled } from '@/shared/ui/hooks/useSettled';
import type { GalaxyToDraw } from './queries';

/** A grid of light, with its bytes and its shape as in numpy. */
export type Lit<Grid extends LightVolume | LightImage> = Omit<Grid, 'array'> & {
  bytes: Uint8Array;
  shape: number[];
};

/** A disk without thickness. */
export interface Sheet extends Omit<LightSheet, 'images'> {
  images: Lit<LightImage>[];
}

/** The light of a galaxy in 3D (see GalaxyLight in the contract). */
export interface GalaxyLight extends Omit<SentLight, keyof Header | 'volumes' | 'sheets'> {
  volumes: Lit<LightVolume>[];
  sheets: Sheet[];
}

const PATH = '/renders/galaxy-light';

type Step = Pick<GalaxyLightRequest, 'size' | 'subpixels'>;

// The first step is quick enough to follow a value that moves. The last one smooths the stripes
// that a layer thinner than a voxel shows.
const FIRST: Step = { size: 64, subpixels: 1 };
const FINE: Step[] = [
  { size: 256, subpixels: 1 },
  { size: 256, subpixels: 2 },
];
const FINER: Step[] = [{ size: 128, subpixels: 1 }, ...FINE];

// The steps of a galaxy since its values changed: the part that was looked at then, and whether a
// finer picture than the first one has come
interface Begun {
  of: string;
  part: LightBox | null;
  isRefined: boolean;
}

// The finer steps begin when nothing has changed for this long
const SETTLE_MS = 200;

/** The galaxy to draw, and the component that is drawn alone; null for all components. */
type Asked = GalaxyToDraw & Pick<GalaxyLightRequest, 'component'>;

/**
 * The light of a galaxy, the newest that has come: of the first step while its values change, and
 * then of finer ones. `partOf` gives the part that is looked at closely, or null for the whole
 * galaxy. When only the part changes, the last picture stays until a finer one of the part has
 * come. Nothing is asked while the galaxy is null.
 */
export function useGalaxyLight(
  galaxy: Asked | null,
  partOf: (light: GalaxyLight) => LightBox | null,
): LastAnswer<GalaxyLight> {
  // The first step is asked again only when the galaxy changes. Of another part it would be no
  // finer than what is shown.
  const of = hashKey([galaxy]);
  const [begun, setBegun] = useState<Begun>({ of, part: null, isRefined: false });
  const first = useLiveQuery(
    {
      ...draftQuery(PATH, galaxy && { ...galaxy, ...FIRST, part: begun.part }),
      select: lightOf,
    },
    galaxy?.component ?? undefined,
  );
  const part = first.data ? partOf(first.data) : null;
  if (begun.of !== of) setBegun({ of, part, isRefined: false });
  const asked = galaxy && { ...galaxy, part };
  const hash = hashKey([asked]);
  const isSettled = useSettled(hash, SETTLE_MS) === hash;
  const isFirstShown = first.isSuccess && !first.isPlaceholderData && !first.isBehind;
  const { queryFn, ...query } = finerQuery(asked, begun.isRefined ? FINE : FINER);
  const finer = useQuery({
    ...query,
    queryFn: isSettled && isFirstShown ? queryFn : skipToken,
    select: lightOf,
  });
  if (finer.data && !begun.isRefined) setBegun({ ...begun, isRefined: true });
  const answer = useLastAnswer(first);
  const data = useNewest([first.data, finer.data]);
  return { ...answer, data, error: answer.error ?? finer.error };
}

/**
 * The query for some steps, one after the other. Its answer is that of the last step that is done.
 * A query that nothing uses any more stops, and its answers are large, so they are not kept.
 */
export function finerQuery(
  asked: (Asked & Pick<GalaxyLightRequest, 'part'>) | null,
  steps: Step[],
) {
  const bodies = asked ? steps.map((step) => ({ ...asked, ...step })) : [];
  const last = bodies.pop() ?? null;
  return queryOptions({
    queryKey: draftQuery(PATH, last).queryKey,
    queryFn:
      last === null
        ? skipToken
        : async ({ client, queryKey, signal }): Promise<Frame<SentLight>> => {
            for (const body of bodies) {
              const answer = await call('post', PATH, { body, signal });
              client.setQueryData<Frame<SentLight>>(queryKey, answer);
            }
            return call('post', PATH, { body: last, signal });
          },
    gcTime: 0,
    retry: false,
  });
}

function lightOf(drawn: Frame<SentLight>): GalaxyLight {
  const { volumes, sheets, face_on, field_width, brightest } = drawn.header;
  const lit = <Grid extends LightVolume | LightImage>({ array, ...grid }: Grid) => {
    const { values, shape } = arrayIn(drawn, array);
    return { ...grid, bytes: values, shape };
  };
  return {
    volumes: volumes.map(lit),
    sheets: sheets.map((sheet) => ({ ...sheet, images: sheet.images.map(lit) })),
    face_on,
    field_width,
    brightest,
  };
}
