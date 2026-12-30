// The screen of a dataset of the project. The picture shows the data. The sheet has the files, the
// properties that GBKFIT reads from the headers, how the dataset was made, and the pieces that use
// it. Edit opens the editor in place of this screen.
//
// A dataset without edits uses the original files. If the data are edited, a preparation writes
// edited copies into the project, and the dataset uses the copies. The original files stay.
import { useEffect, useMemo, useState } from 'react';
import { NO_DRAFT } from '@/entities/dataset/draft';
import { useDataFiles } from '@/entities/dataset/files';
import { datasetKindOf } from '@/entities/dataset/kinds';
import { draftOfDataset } from '@/entities/dataset/options';
import { draftOfPreparation, originalsOf } from '@/entities/dataset/preparation';
import { isReading, preparationOf } from '@/entities/dataset/resolved';
import { useDatasetProblems } from '@/entities/dataset/useDatasetProblems';
import { useDatasetTitle } from '@/entities/dataset/useDatasetTitle';
import { useKindInfo } from '@/entities/dataset/useKindInfo';
import { useResolved } from '@/entities/dataset/useResolved';
import { useProjectPath } from '@/entities/location/pageLocation';
import { usePiece } from '@/entities/piece/queries';
import { forgetHandedOver, handedOver } from '@/features/drafts/handedOver';
import { usePieceHead } from '@/features/pieces/PieceMenu';
import { ScreenHead } from '@/features/pieces/ScreenHead';
import { UsedBy } from '@/features/pieces/UsedBy';
import { UPDATE_FIRST, useOlder } from '@/features/projects/OlderProject';
import { hasError } from '@/shared/lib/problems';
import { Button } from '@/shared/ui/button/Button';
import { Section } from '@/shared/ui/sheet/Section';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { Note } from '@/shared/ui/state/Note';
import { Picture } from '@/shared/ui/view/Picture';
import { ScreenState } from '@/shared/ui/view/ScreenFrame';
import { useCopyConfig } from './copyConfig';
import { DatasetFrame } from './DatasetFrame';
import { EditDatasetScreen } from './EditDatasetScreen';
import type { Editing } from './editor/editing';
import { Files } from './files/Files';
import { MadeFrom } from './MadeFrom';
import { DataProperties } from './Properties';
import { hasSpectralChoices, SpectralFields } from './Spectral';
import { DatasetViewer, NO_SELECTION } from './Viewer';

export function DatasetScreen({ name }: { name: string }) {
  const project = useProjectPath();
  const piece = usePiece(project, 'datasets', name);
  const options = piece.data?.content;
  const kind = datasetKindOf(options?.type);
  const info = useKindInfo(kind);
  const title = useDatasetTitle(options?.type);
  const copying = useCopyConfig(options);
  const head = usePieceHead(project, 'datasets', name, { more: copying.entries });
  const isOlder = useOlder();
  const [selection, setSelection] = useState(NO_SELECTION);
  const draft = useMemo(
    () => (info && options ? draftOfDataset(info, options, project) : NO_DRAFT),
    [info, options, project],
  );
  const resolved = useResolved(kind ?? 'cube', draft);
  const problems = useDatasetProblems(project, info && options ? resolved : null, {
    ofValues: true,
  });

  const record = preparationOf(resolved);
  const originals = record ? originalsOf(record) : [];
  const known = useDataFiles(originals.map((file) => ({ file })));

  const [editing, setEditing] = useState(() =>
    handedOver<Editing>(project, { folder: 'datasets', name }),
  );
  useEffect(forgetHandedOver, []);
  if (editing && info && piece.data)
    return (
      <EditDatasetScreen
        project={project}
        name={name}
        info={info}
        saved={piece.data}
        record={record ?? null}
        editing={editing}
        onDone={() => setEditing(null)}
      />
    );
  // The editor of a prepared dataset starts with the original files and the edits of the
  // preparation. If an original file is gone, or if there was no preparation, it starts with the
  // files of the dataset.
  const edit = () => {
    if (!info || !options) return;
    const canRedo = record && originals.every((original) => !known(original).error);
    const saved = canRedo ? draftOfPreparation(info, options, record, project) : draft;
    setEditing({ saved, shown: saved });
  };
  const isUnknown = options !== undefined && kind === undefined;
  return (
    <DatasetFrame problems={problems}>
      <ScreenHead title={head.title} menu={head.menu}>
        {info && (
          <Button
            disabled={isOlder}
            title={isOlder ? UPDATE_FIRST : 'Changes its files and how they are prepared'}
            onClick={edit}
          >
            Edit
          </Button>
        )}
      </ScreenHead>
      {copying.said}
      <ScreenState
        error={
          piece.error?.message ??
          (isUnknown ? `type '${String(options.type)}' has no screen` : null)
        }
      />
      {info && options && (
        <SheetLayout
          picture={
            <Picture label="The data">
              <DatasetViewer
                resolved={resolved}
                dataset={
                  hasError(problems) || isReading(resolved)
                    ? null
                    : { kind: 'dataset', project, dataset: options }
                }
                edits={null}
                selection={selection}
                onSelection={setSelection}
              />
            </Picture>
          }
          sheet={
            <Sheet label="The dataset">
              <Section id="ds-made" title="Made from">
                {record === undefined ? (
                  <Note>…</Note>
                ) : (
                  <MadeFrom project={project} info={info} dataset={options} record={record} />
                )}
              </Section>
              <Files project={project} resolved={resolved} />
              <Section id="ds-properties" title="Properties">
                <DataProperties resolved={resolved} kindTitle={title} />
              </Section>
              {hasSpectralChoices(resolved) && (
                <Section id="ds-spectral" title="Spectral axis">
                  <SpectralFields resolved={resolved} />
                </Section>
              )}
              <UsedBy project={project} folder="datasets" name={name} />
            </Sheet>
          }
        />
      )}
    </DatasetFrame>
  );
}
