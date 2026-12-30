// The screen of a fitter, i.e. of a piece in fitters/ that fits can name as their fitter (see
// Fitter in the library).
//
// The sheet has the type of the fitter, with a menu of the fitters of the library by family, a row
// for each of its options (see OptionRows), and the fits that use it. The library's problems are
// shown at the options.
//
// The picture is a table of the fitters of the library, as each declares itself (see /library of
// the server): what it is and what it gives, whether it evaluates points in batches, what the free
// parameters of its fits have, and what it needs. The type of this fitter is marked, and a click on
// another name chooses that one.
//
// Save, also Ctrl+S, writes the edits to the file.
import { useFitterDescription } from '@/entities/fit/queries';
import { useLibrary } from '@/entities/library/queries';
import { retyped } from '@/entities/library/newItems';
import { typesOf, type TypeChoice } from '@/entities/library/schema';
import { useProjectPath } from '@/entities/location/pageLocation';
import { usePieceHead } from '@/features/pieces/PieceMenu';
import { ScreenHead } from '@/features/pieces/ScreenHead';
import { UsedBy } from '@/features/pieces/UsedBy';
import { useEditedPiece } from '@/features/drafts/useEditedPiece';
import { OptionsContext } from '@/features/options/context';
import { FitterOptionRows, FitterRow } from '@/features/options/fitterOptions';
import type { FitterKind } from '@/shared/api/contract';
import { useSettled } from '@/shared/ui/hooks/useSettled';
import { PlainSection } from '@/shared/ui/sheet/PlainSection';
import { Section } from '@/shared/ui/sheet/Section';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { ProblemsProvider } from '@/shared/ui/state/ProblemsProvider';
import { Table } from '@/shared/ui/table/Table';
import { Faint } from '@/shared/ui/text/Faint';
import { FigureTitle } from '@/shared/ui/view/FigureTitle';
import { Picture } from '@/shared/ui/view/Picture';
import { ScreenFrame, ScreenState } from '@/shared/ui/view/ScreenFrame';
import styles from './FitterKinds.module.css';

export function FitterScreen({ name }: { name: string }) {
  const project = useProjectPath();
  const edited = useEditedPiece(project, 'fitters', name);
  const head = usePieceHead(project, 'fitters', name);
  const options = edited.options;
  const defs = edited.defs;
  // The problems are read when the user stops typing
  const settled = useSettled(options, 300);
  const described = useFitterDescription(settled ? { project, content: settled } : null);
  const kinds = useLibrary().data?.fitter_kinds ?? [];
  const types = typesOf(defs, 'fitter');
  const type = typeof options?.type === 'string' ? options.type : null;
  return (
    <ProblemsProvider problems={described.problems}>
      <ScreenFrame>
        <ScreenHead title={head.title} saving={edited} menu={head.menu} />
        <ScreenState error={edited.error?.message} reading={!(options && defs) && 'the fitter'} />
        {options && defs && (
          <SheetLayout
            sheet={
              <OptionsContext value={{ defs, pieces: edited.pieces }}>
                <Sheet label="The fitter">
                  <PlainSection id="ft-type">
                    <ProblemField path={[]} label="The fitter">
                      <FitterRow options={options} onChange={edited.set} />
                    </ProblemField>
                  </PlainSection>
                  <Section id="ft-options" title="Options">
                    <FitterOptionRows options={options} path={[]} onChange={edited.set} />
                  </Section>
                  <UsedBy project={project} folder="fitters" name={name} />
                </Sheet>
              </OptionsContext>
            }
            picture={
              <FitterKinds
                kinds={kinds}
                types={types}
                current={type}
                onChoose={(chosen) =>
                  chosen !== type && edited.set(retyped(defs, 'fitter', options, chosen))
                }
              />
            }
          />
        )}
      </ScreenFrame>
    </ProblemsProvider>
  );
}

// The fitters of the library by family, as each declares itself. The current one is marked. A click
// on the name of another chooses it.
function FitterKinds({
  kinds,
  types,
  current,
  onChoose,
}: {
  kinds: FitterKind[];
  types: TypeChoice[];
  current: string | null;
  onChoose: (type: string) => void;
}) {
  const yes = (value: boolean) => (value ? 'yes' : <Faint>no</Faint>);
  return (
    <Picture label="The fitters">
      <div className={styles.picture}>
        <FigureTitle title="Choose a fitter" />
        <Table className={styles.kinds}>
          <thead>
            <tr>
              <th>Fitter</th>
              <th>Family</th>
              <th>Posterior</th>
              <th>Evidence</th>
              <th title="Whether it evaluates points at once, which workers share">Parallel</th>
              <th title="The properties of the free parameters (under params) that it reads">
                Numbers of a free parameter
              </th>
              <th>Needs</th>
            </tr>
          </thead>
          <tbody>
            {kinds.map((kind) => {
              const choice = types.find((t) => t.value === kind.type);
              const needs = [
                ...kind.needs,
                ...(kind.min_free > 1 ? [`at least ${kind.min_free} free parameters`] : []),
              ];
              return (
                <tr key={kind.type} aria-current={kind.type === current || undefined}>
                  <td>
                    <button
                      type="button"
                      className={styles.name}
                      title={[kind.type, choice?.description].filter(Boolean).join('\n')}
                      onClick={() => onChoose(kind.type)}
                    >
                      {choice?.label ?? kind.type}
                    </button>
                  </td>
                  <td>{kind.family_title}</td>
                  <td>{yes(kind.provides.includes('posterior'))}</td>
                  <td>{yes(kind.provides.includes('evidence'))}</td>
                  <td>{yes(kind.is_batched)}</td>
                  <td>{kind.properties ? kind.properties.join(', ') : 'those of its optimizer'}</td>
                  <td>{needs.length ? needs.join(', ') : <Faint>–</Faint>}</td>
                </tr>
              );
            })}
          </tbody>
        </Table>
      </div>
    </Picture>
  );
}
