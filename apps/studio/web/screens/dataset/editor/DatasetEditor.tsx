import { useState } from 'react';
import { kept } from '@/entities/dataset/arrays';
import { dataKey } from '@/entities/dataset/draft';
import { KINDS } from '@/entities/dataset/kinds';
import { datasetOptions } from '@/entities/dataset/options';
import { hasEdits, NO_EDITS, type PrepEdits } from '@/entities/dataset/prepEdits';
import { isReading } from '@/entities/dataset/resolved';
import { useDatasetTitle } from '@/entities/dataset/useDatasetTitle';
import { hasError } from '@/shared/lib/problems';
import { useStateOf } from '@/shared/lib/useStateOf';
import type { Region } from '@/shared/map/pixels';
import { Button } from '@/shared/ui/button/Button';
import { Segments } from '@/shared/ui/field/Segments';
import { Section } from '@/shared/ui/sheet/Section';
import { Sheet, SheetLayout } from '@/shared/ui/sheet/Sheet';
import { ProblemField } from '@/shared/ui/state/ProblemField';
import { Picture } from '@/shared/ui/view/Picture';
import { ToolText } from '@/shared/ui/view/ToolBar';
import { Files } from '../files/Files';
import { PrepareForm } from '../Prepare';
import { DataProperties } from '../Properties';
import { hasSpectralChoices, SpectralFields } from '../Spectral';
import { DatasetViewer, NO_SELECTION, type Selection } from '../Viewer';
import { KindRow } from './KindRow';
import { PreviewBar } from './PreviewBar';
import type { Editor } from './useEditor';

// The files that the picture shows: the original files or the prepared files
type Shown = 'original' | 'prepared';

// The body of the screen of a new or an edited dataset. The picture shows the data. The sheet has
// the files, the properties from the headers, the spectral axis and the edits.
export function DatasetEditor({
  project,
  editor,
  isNew = false,
}: {
  project: string;
  editor: Editor;
  isNew?: boolean;
}) {
  const { state, resolved, preview } = editor;
  const { kind, draft } = state;
  const title = useDatasetTitle(KINDS[kind].type);
  // The key of the item whose files were changed last. The view starts with its map.
  const [lastSet, setLastSet] = useState<string>();
  const [selections, select] = useSelections(dataKey(draft));

  // When a new preview is ready, the picture shows the prepared files
  const { resolved: prepared } = preview;
  const previewId = prepared && preview.preparation?.id;
  const [chosen, setChosen] = useStateOf<Shown>(previewId, 'prepared');
  const isPrepared = chosen === 'prepared' && prepared !== null;
  const shown: Shown = isPrepared ? 'prepared' : 'original';
  const data = isPrepared ? prepared : resolved;
  const canShowDataset = isPrepared
    ? !isReading(data)
    : !editor.isReading && !hasError(editor.problems);

  const isEdited = hasEdits(
    draft.edits,
    resolved.slots.map((slot) => slot.key),
  );
  const { region, band } = selections.original;
  const cropToSelection = () =>
    state.setEdits({
      ...(region ? cropTo(region) : {}),
      ...(band && kind === 'cube' ? { channels: [String(band[0]), String(band[1])] } : {}),
    });
  const read = resolved.slots.map((slot) => resolved.arrays[slot.key]?.found.data);
  const first = read.find((array) => array !== undefined);
  const hasData = resolved.slots.some((slot) => draft.items[slot.key].files.data !== undefined);
  return (
    <SheetLayout
      picture={
        <Picture label="The data">
          <DatasetViewer
            key={shown}
            resolved={data}
            dataset={
              canShowDataset
                ? { kind: 'dataset', project, dataset: datasetOptions(data, project) }
                : null
            }
            edits={isPrepared ? null : draft.edits}
            onCrop={isPrepared ? undefined : (crop) => state.setEdits(cropTo(crop))}
            selection={selections[shown]}
            onSelection={(selection) => select(shown, selection)}
            start={lastSet}
            tools={
              prepared && (
                <>
                  <Segments
                    options={[
                      { value: 'original', label: 'Original' },
                      { value: 'prepared', label: 'Prepared' },
                    ]}
                    value={chosen}
                    label="The files shown"
                    onChange={setChosen}
                  />
                  {isPrepared && preview.status === 'stale' && (
                    <ToolText>Of earlier edits</ToolText>
                  )}
                </>
              )
            }
          />
        </Picture>
      }
      sheet={
        <Sheet label="The dataset">
          {isNew && <KindRow kind={kind} onChange={state.setKind} />}
          <Files
            project={project}
            resolved={resolved}
            onItem={(key, edit) => {
              setLastSet(key);
              state.editItem(key, edit);
            }}
            onAdd={(key) => {
              setLastSet(key);
              state.addItem(key);
            }}
            onRemove={state.removeItem}
            onFootprint={state.setFootprint}
            onEdits={state.setEdits}
          />
          {hasData && (
            <Section id="ds-properties" title="Properties">
              <DataProperties resolved={resolved} kindTitle={isNew ? null : title} />
            </Section>
          )}
          {hasSpectralChoices(resolved) && (
            <Section id="ds-spectral" title="Spectral axis">
              <SpectralFields resolved={resolved} onChange={state.setSpectral} />
            </Section>
          )}
          {first && kept(first).length === KINDS[kind].ndim && (
            <Section
              id="ds-prepare"
              title="Prepare"
              actions={
                <Button
                  kind="small"
                  disabled={!isEdited}
                  title="Clears the edits"
                  onClick={() => state.setEdits(NO_EDITS)}
                >
                  Clear
                </Button>
              }
            >
              <ProblemField path={['prepare']} label="Prepare">
                <PrepareForm
                  resolved={resolved}
                  onEdits={state.setEdits}
                  onCropToSelection={region || band ? cropToSelection : undefined}
                />
                {isEdited && <PreviewBar editor={editor} onShow={() => setChosen('prepared')} />}
              </ProblemField>
            </Section>
          )}
        </Sheet>
      }
    />
  );
}

// The selection on the original data and the selection on the prepared data. They are separate,
// because the pixels differ, e.g. after a crop. Both are cleared when the data come from another
// file.
function useSelections(files: string) {
  const none: Record<Shown, Selection> = { original: NO_SELECTION, prepared: NO_SELECTION };
  const [made, setMade] = useState({ files, selections: none });
  const selections = made.files === files ? made.selections : none;
  const select = (of: Shown, selection: Selection) =>
    setMade({ files, selections: { ...selections, [of]: selection } });
  return [selections, select] as const;
}

// The edits that crop the data to a region of their pixels
const cropTo = ([x0, x1, y0, y1]: Region): Partial<PrepEdits> => ({
  x: [String(x0), String(x1)],
  y: [String(y0), String(y1)],
});
