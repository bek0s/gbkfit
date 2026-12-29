// What a board exports: its view as a figure on white, and its models as the
// observation records them.
import { useState, type RefObject } from 'react';
import { call } from '@/shared/api/client';
import { fileNameOf, save } from '@/shared/lib/save';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import type { BoardModel } from './models';

export function useExports({
  name,
  view,
  pictures,
  models,
}: {
  // What the files are named after
  name: string;
  view: string | undefined;
  pictures: RefObject<HTMLDivElement | null>;
  models: BoardModel[];
}): { entries: MenuEntry[]; failed: string | null } {
  const [failed, setFailed] = useState<string | null>(null);
  const saving = (what: () => Promise<void>) => () => {
    setFailed(null);
    what().catch((error) => setFailed(error instanceof Error ? error.message : String(error)));
  };
  // Its code is read as it is first wanted
  const saveView = (format: 'png' | 'pdf') =>
    saving(async () => {
      const { savePdf, savePng } = await import('@/shared/figure/save');
      if (pictures.current)
        await (format === 'png' ? savePng : savePdf)(pictures.current, fileNameOf(name, view));
    });
  const isSeveral = models.length > 1;
  const saveModels = saving(async () => {
    for (const model of models) {
      const { of, items } = model.evaluated;
      for (const { name: item } of items) {
        const parts = [isSeveral ? model.name : null, 'model', items.length > 1 ? item : null];
        const file = await call('post', '/evaluations/fits', { body: { of, item, kind: 'model' } });
        save(file, `${fileNameOf(name, ...parts)}.fits`);
      }
    }
  });
  return {
    failed,
    entries: [
      { label: 'View as PNG', onClick: saveView('png') },
      { label: 'View as PDF', onClick: saveView('pdf') },
      ...(models.length
        ? [{ label: isSeveral ? 'Models as FITS' : 'Model as FITS', onClick: saveModels }]
        : []),
    ],
  };
}
