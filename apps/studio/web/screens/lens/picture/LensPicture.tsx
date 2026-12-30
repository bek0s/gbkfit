// The picture of a lens. The image plane shows the images of a round test source, or the
// convergence or the magnification of the lens. It also has the critical curves, and the handles of
// the selected piece, which set the parameters of the piece. The source plane shows the caustics
// and the test source, which can be dragged. The numbers of the test source are under the source
// plane, and are not saved.
import { useState, type ReactNode } from 'react';
import type { Source } from '@/entities/lens/deflection';
import type { LensDrawing } from '@/entities/lens/queries';
import { significant } from '@/shared/lib/format';
import { ColourBar } from '@/shared/map/ColourBar';
import { KeyLine } from '@/shared/plot/PlotKey';
import { Checkbox } from '@/shared/ui/field/Checkbox';
import { useEscape } from '@/shared/ui/hooks/keys';
import { Empty } from '@/shared/ui/state/Empty';
import { Failure } from '@/shared/ui/state/Note';
import { Waiting } from '@/shared/ui/state/Waiting';
import { BeforeError, FigureTitle, type PictureNote } from '@/shared/ui/view/FigureTitle';
import { Picture, PictureBody } from '@/shared/ui/view/Picture';
import { FieldTool, ToolBar } from '@/shared/ui/view/ToolBar';
import { ViewTabs } from '@/shared/ui/view/ViewTabs';
import type { CentreDot, Handles } from './handles';
import { ImagePlane } from './ImagePlane';
import styles from './LensPicture.module.css';
import { CAUSTIC, COLOURS, CRITICAL, MODES, type Mode } from './modes';
import { SourcePlane } from './SourcePlane';
import { TestSource } from './TestSource';

export function LensPicture({
  view,
  note,
  isLate,
  onZoom,
  onFit,
  source,
  onSource,
  selected,
  handles,
  dots,
  onPick,
  onClearPick,
  onHandle,
}: {
  // The drawing of the server; undefined if there is none yet
  view: LensDrawing | undefined;
  note: PictureNote | null;
  // Whether the drawing is older than the lens for a noticeable time
  isLate: boolean;
  onZoom: (isWider: boolean) => void;
  // Fits the field to the lens
  onFit: () => void;
  source: Source;
  onSource: (source: Source) => void;
  // The name of the selected piece, and its handles
  selected: string | null;
  handles: Handles | null;
  // The centres of the other pieces
  dots: CentreDot[];
  onPick: (piece: string) => void;
  onClearPick: () => void;
  // Sets the value of a parameter, by its name
  onHandle: (name: string, value: number) => void;
}) {
  const [mode, setMode] = useState<Mode>('images');
  const [hasCurves, setHasCurves] = useState(true);
  const [hasHandles, setHasHandles] = useState(true);
  const shown = hasHandles ? handles : null;
  useEscape(selected === null ? null : onClearPick);
  return (
    <Picture label="The picture of the lens" stale={note?.isBad || isLate}>
      <ViewTabs label="What the image plane shows" items={MODES} value={mode} onChange={setMode} />
      <ToolBar
        end={
          <FieldTool
            text={view ? `${significant(2 * view.half_width, 3)}″` : ''}
            whole="Fit the field to the lens"
            inNarrow="steps"
            onWider={view && (() => onZoom(true))}
            onNarrower={view && (() => onZoom(false))}
            onWhole={view && onFit}
          />
        }
      >
        <Checkbox
          checked={hasCurves}
          onChange={setHasCurves}
          label="Curves"
          title="The critical curves and the caustics"
        />
        <Checkbox
          checked={hasHandles}
          onChange={setHasHandles}
          label="Handles"
          title="The handles of the piece selected, and the centres of the others"
        />
      </ToolBar>
      {view ? (
        <PictureBody className={styles.planes}>
          <figure className={styles.image}>
            <FigureTitle title="Image plane">
              <span className={styles.key}>
                {note ? (
                  <PlaneNote {...note} />
                ) : (
                  <>
                    {hasCurves && view.critical.length > 0 && (
                      <LineKey colour={CRITICAL}>critical curves</LineKey>
                    )}
                    {shown?.kind === 'shape' && shown.names.posa && (
                      <LineKey colour="fg" dash="4 3">
                        {shown.names.theta_e ? 'mass contour' : 'shape'}{' '}
                        <span className={styles.keyOf}>of {selected}</span>
                      </LineKey>
                    )}
                  </>
                )}
              </span>
            </FigureTitle>
            <ImagePlane
              view={view}
              source={source}
              mode={mode}
              hasCurves={hasCurves}
              handles={shown}
              dots={hasHandles ? dots : []}
              onPick={onPick}
              onHandle={onHandle}
            />
            <ColourBar {...COLOURS[mode]} unit="" />
          </figure>
          <div className={styles.side}>
            <figure>
              <FigureTitle title="Source plane">
                <span className={styles.key}>
                  {hasCurves && view.caustics.length > 0 && (
                    <LineKey colour={CAUSTIC}>caustics</LineKey>
                  )}
                </span>
              </FigureTitle>
              <SourcePlane view={view} source={source} hasCurves={hasCurves} onSource={onSource} />
            </figure>
            <TestSource view={view} source={source} onSource={onSource} />
          </div>
        </PictureBody>
      ) : (
        <PictureBody>
          {note ? (
            <Empty>{note.isBad ? <Failure>{note.text}</Failure> : note.text}</Empty>
          ) : (
            <Waiting />
          )}
        </PictureBody>
      )}
    </Picture>
  );
}

const PlaneNote = ({ text, isBad }: PictureNote) =>
  isBad ? <BeforeError why={text} /> : <span title={text}>{text}</span>;

// The entry of a line in the key of a plane
const LineKey = ({
  colour,
  dash,
  children,
}: {
  colour: string;
  dash?: string;
  children: ReactNode;
}) => (
  <span>
    <KeyLine colour={colour} dash={dash} />
    {children}
  </span>
);
