import { withoutKey, type Options } from '@/entities/fit/recipe';
import { useLibrary } from '@/entities/library/queries';
import { isObject, typesOf, type Defs } from '@/entities/library/schema';
import { usePieces } from '@/entities/piece/queries';
import { openBlock } from '@/entities/project/place';
import {
  FitterOptionRows,
  fitterOptionsText,
  fitterTypeEntries,
  useFitterOptions,
} from '@/features/options/fitterOptions';
import { Button } from '@/shared/ui/button/Button';
import { ChoiceBox } from '@/shared/ui/field/Select';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { Fact, Row, RowActions } from '@/shared/ui/sheet/Row';
import { SheetBlock } from '@/shared/ui/sheet/SheetBlock';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { useRecipe } from './context';

// The fitter of the fit: one of the project, which the fits that name it share, with
// what opens it and what makes a copy of it the fit's own; or one written in the fit,
// of a type of the library, with a row for each of its options
export function FitterBlock({ defs }: { defs: Defs }) {
  const { project, setup, edit, blocks } = useRecipe();
  const { fitter } = setup;
  const named = typeof fitter === 'string' ? fitter : null;
  const own = isObject(fitter) ? fitter : null;
  const shared = blocks.fitters ?? [];
  const sharedPieces = usePieces(project, 'fitters', shared);
  const shown = useFitterOptions(project, fitter);
  const kinds = useLibrary().data?.fitter_kinds ?? [];
  const types = typesOf(defs, 'fitter');
  const type = types.find(({ value }) => value === shown?.type);
  const set = (next: unknown) =>
    edit((now) => (next === undefined ? withoutKey(now, 'fitter') : { ...now, fitter: next }));
  const textOf = (options: Options) =>
    [
      types.find(({ value }) => value === options.type)?.label ?? String(options.type ?? ''),
      fitterOptionsText(defs, options),
    ]
      .filter(Boolean)
      .join(', ');
  const entries: MenuEntry[] = [
    ...(shared.length > 0 ? [{ section: 'Of the project' }] : []),
    ...shared.map((name, i) => {
      const options = sharedPieces[i]?.content;
      return {
        label: name,
        description: options && textOf(options),
        current: name === named,
        onClick: () => set(name),
      };
    }),
    ...fitterTypeEntries(kinds, types, defs, own, set),
  ];
  return (
    <SheetBlock>
      <ProblemField path={['fitter']} label="The fitter">
        <Row
          heading
          label="Fitter"
          control={
            <ChoiceBox
              label="The fitter"
              text={named ?? type?.label ?? (fitter == null ? 'None' : String(own?.type ?? ''))}
              title={type?.description}
              faint={fitter == null}
              width={368}
              searchable
              entries={entries}
            />
          }
        />
        {own && <FitterOptionRows options={own} path={['fitter']} onChange={set} />}
      </ProblemField>
      {named && (
        <>
          <Fact label="Of the project">
            {shown ? textOf(shown) : shown === undefined ? 'Reading…' : `No fitter ${named}`}
          </Fact>
          <RowActions>
            {shared.includes(named) && (
              <Button kind="small" onClick={() => openBlock('fitters', named)}>
                Open {named}
              </Button>
            )}
            {shown && (
              <Button
                kind="small"
                title="A copy of it in this fit, to change here alone"
                onClick={() => set({ ...shown })}
              >
                Make it this fit's own
              </Button>
            )}
          </RowActions>
        </>
      )}
    </SheetBlock>
  );
}
