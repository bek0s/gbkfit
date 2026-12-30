// The pictures of a comparison: which there are, and what each says it is.
import type { ReactNode } from 'react';
import { significant } from '@/shared/lib/format';
import { Dot } from '@/shared/ui/text/Dot';
import type { Compared } from './compared';
import { levelsText } from './contours';
import type { PictureSlot } from './layout';
import type { BoardModel } from './models';
import { rmsText, type ResidualMode } from './residuals';

const PARTS_FIRST = (a: BoardModel, b: BoardModel) =>
  Number(b.part ?? false) - Number(a.part ?? false);

// The data, the models, those of a part alone first, and their residuals,
// but of those of a part
export function slotsOf(
  models: BoardModel[],
  has: { data: boolean; residual: (model: number) => boolean },
): PictureSlot[] {
  const order = [...models.keys()].sort((a, b) => PARTS_FIRST(models[a], models[b]));
  return [
    ...(has.data ? [{ kind: 'data' as const, model: 0 }] : []),
    ...order.map((model) => ({ kind: 'model' as const, model })),
    ...order
      .filter((model) => !models[model].part && has.residual(model))
      .map((model) => ({ kind: 'residual' as const, model })),
  ];
}

// What a picture shows of a comparison
export function shownIn<T>(
  { data, models }: Compared<T>,
  { kind, model }: PictureSlot,
): T | undefined {
  return kind === 'data' ? data : models[model]?.[kind];
}

// The title of a picture (several: that of a model has the mark of its colour)
export function pictureTitle(
  { kind, model }: PictureSlot,
  models: BoardModel[],
  several: boolean,
): ReactNode {
  if (kind === 'data') return 'Data';
  const { name, colour } = models[model];
  if (kind === 'residual') return several ? `${name}, residual` : 'Residual';
  if (!several) return name;
  return (
    <>
      <Dot colour={colour} />
      {name}
    </>
  );
}

// What is said beside it: of a model, what it is (e.g. at the start values),
// or of several, the reduced χ² of the data; of residuals, their rms
export function slotAbout(
  { kind, model }: PictureSlot,
  models: BoardModel[],
  several: boolean,
  mode: ResidualMode,
  values: Float32Array | undefined,
): string | undefined {
  if (kind === 'data') return undefined;
  if (kind === 'residual') return rmsText(values, mode);
  const { chi2, about } = models[model];
  return about ?? (several && chi2 !== null ? `χ²ᵣ ${significant(chi2, 4)}` : undefined);
}

// The same for who cannot see it
export function slotLabel({ kind, model }: PictureSlot, models: BoardModel[]): string {
  if (kind === 'data') return 'The data';
  return `${models[model].name}${kind === 'residual' ? ', the residual' : ''}`;
}

// What a figure of the models says of them: the reduced χ² of one, as those of
// several are beside their names, and the levels of the contours, if any
export function captionOf(
  models: BoardModel[],
  several: boolean,
  contours: { hasErrors: boolean } | null = null,
): string[] {
  const { chi2 } = models[0];
  return [
    ...(!several && chi2 !== null ? [`χ²ᵣ ${significant(chi2, 4)}`] : []),
    ...(contours ? [`contours of the model ${levelsText(contours.hasErrors)}`] : []),
  ];
}
