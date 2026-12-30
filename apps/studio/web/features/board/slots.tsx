// Which pictures a comparison has, and what each says about itself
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

// The pictures in their order: the data, the parts of a model, the models, and the residuals of the
// models. Parts have no residuals.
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

// What a picture shows
export function shownIn<T>(
  { data, models }: Compared<T>,
  { kind, model }: PictureSlot,
): T | undefined {
  return kind === 'data' ? data : models[model]?.[kind];
}

// The title of a picture. If there are several models, a dot of its colour is before the name of
// each.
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

// The text beside the title of a picture. For a model it is what the model says about itself, e.g.
// 'at the start values', or, if there are several, its reduced χ². For residuals it is their rms.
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

// The label of a picture for screen readers
export function slotLabel({ kind, model }: PictureSlot, models: BoardModel[]): string {
  if (kind === 'data') return 'The data';
  return `${models[model].name}${kind === 'residual' ? ', the residual' : ''}`;
}

// The caption of an exported figure: the reduced χ² of a single model, and the levels of the
// contours, if they are drawn. The reduced χ² of several models are beside their names.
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
