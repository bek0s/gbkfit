import { useCallback } from 'react';
import { partsOf } from '@/entities/galaxy/colours';
import { useLibrary } from '@/entities/library/queries';
import type { OwnerMap } from '@/entities/parameter/transition';
import { setAt, type Path } from '@/shared/lib/options';
import { useRemembered } from '@/shared/lib/remember';
import { Sheet } from '@/shared/ui/sheet/Sheet';
import { useProblemReveal } from '@/shared/ui/state/ProblemsProvider';
import { Tabs } from '@/shared/ui/view/Tabs';
import type { GalaxyDraft } from '../useGalaxyDraft';
import { GalaxySheetContext, type GalaxySheetScope } from './context';
import { Model, type ModelProps } from './model/Model';
import { Params } from './Params';

// The sheet of a galaxy, with two tabs: the model, and all the parameters as one list
export function GalaxySheet({
  project,
  draft,
  field,
  masses,
  kpcPerArcsec,
  ...model
}: Pick<GalaxySheetScope, 'project' | 'field' | 'masses' | 'kpcPerArcsec'> & {
  draft: GalaxyDraft;
} & ModelProps) {
  const [tab, setTab] = useRemembered<'model' | 'params'>('galaxy-sheet-tab', 'model');
  useProblemReveal(
    useCallback((at) => setTab(at.includes('properties') ? 'params' : 'model'), [setTab]),
  );
  const types = useLibrary().data?.component_types;
  const { defs, params } = draft;
  const { options = {}, properties = {} } = draft.value ?? {};
  const parts = partsOf(options);
  const scope = defs &&
    types && {
      project,
      draft,
      options,
      params,
      properties,
      defs,
      types,
      colours: {
        components: parts.components.map(({ colour }) => colour),
        mass: parts.mass.map(({ colour }) => colour),
      },
      masses,
      field,
      kpcPerArcsec,
      set: (path: Path, value: unknown, moved?: OwnerMap) =>
        draft.edit(({ options }) => ({ options: setAt(options, path, value), moved })),
    };
  return (
    <Sheet
      label="The galaxy"
      head={
        <Tabs
          label="Its options"
          items={[
            { value: 'model', label: 'Model' },
            {
              value: 'params',
              label: 'Parameters',
              count: draft.isReading ? undefined : params.length,
            },
          ]}
          value={tab}
          onChange={setTab}
        />
      }
    >
      {scope && (
        <GalaxySheetContext value={scope}>
          {tab === 'model' ? <Model {...model} /> : <Params />}
        </GalaxySheetContext>
      )}
    </Sheet>
  );
}
