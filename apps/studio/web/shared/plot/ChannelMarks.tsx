// Marks on the plot of a spectrum: bands of channels, the width of a line, and the channel that the
// map shows.
import { useState } from 'react';
import type { Width } from '@/shared/lib/contour';
import { handleProps } from '@/shared/ui/hooks/drag';
import { AxisText } from './Axes';
import styles from './ChannelMarks.module.css';
import { useChannelPlaces, type Band } from './channels';

// Dims the channels outside a band
export function BandMark({ band }: { band: Band }) {
  const { width, height, edgesOf } = useChannelPlaces();
  const [left, right] = edgesOf(band);
  return (
    <>
      <rect className={styles.out} width={left} height={height} />
      <rect className={styles.out} x={right} width={width - right} height={height} />
    </>
  );
}

// The two edges of a band, e.g. of a crop
export function BandEdges({ band }: { band: Band }) {
  const { height, edgesOf } = useChannelPlaces();
  return edgesOf(band).map((x, i) => (
    <line key={i} className={styles.edge} x1={x} x2={x} y2={height} />
  ));
}

// The width of a profile at a level, e.g. at half its peak, with a label at its right end
export function LevelWidth({ level, from, to, label }: Width & { label: string }) {
  const { xOf, yOf } = useChannelPlaces();
  return (
    <>
      <line className={styles.width} x1={xOf(from)} x2={xOf(to)} y1={yOf(level)} y2={yOf(level)} />
      <AxisText x={xOf(to) + 10} y={yOf(level) - 5}>
        {label}
      </AxisText>
    </>
  );
}

// The line at the channel that the map shows, if the plot shows this channel
export function ChannelLine({ channel }: { channel: number }) {
  const { shown, height, xOf } = useChannelPlaces();
  if (channel < shown[0] || channel > shown[1]) return null;
  return <NowLine x={xOf(channel)} height={height} />;
}

// The grip that drags the line of the channel. If the plot does not show the channel, there is an
// arrow at the edge on that side instead. A click on the arrow brings the channel into the plot.
export function ChannelGrip({
  channel,
  text,
  onScrub,
  onReveal,
}: {
  channel: number;
  // The name of the channel, shown during a drag
  text: string;
  onScrub: (channel: number) => void;
  onReveal: (channel: number) => void;
}) {
  const { shown, height, xOf, channelAt } = useChannelPlaces();
  const [first, last] = shown;
  if (channel >= first && channel <= last)
    return (
      <Grip
        left={xOf(channel)}
        height={height}
        text={text}
        onAt={(clientX) => {
          const now = channelAt(clientX);
          if (now !== channel) onScrub(now);
        }}
      />
    );
  const isBefore = channel < first;
  return (
    <button
      type="button"
      className={styles.beyond}
      data-side={isBefore ? 'left' : 'right'}
      style={{ top: height / 2 }}
      title={`The channel shown (${channel}) is ${isBefore ? 'before' : 'after'} these: show it`}
      onClick={() => onReveal(channel)}
    >
      {isBefore ? '‹' : '›'}
    </button>
  );
}

// A grip at the top of a line of a plot. A drag gives the place of the pointer on the screen, and
// `text` is shown during the drag.
export function Grip({
  left,
  height,
  text,
  onAt,
}: {
  left: number;
  height: number;
  text: string;
  onAt: (clientX: number) => void;
}) {
  const [isDragged, setDragged] = useState(false);
  return (
    <span
      className={styles.grip}
      data-export="skip"
      style={{ left, height }}
      title="Drag: the channel shown (← → step)"
      {...handleProps<HTMLSpanElement>(
        (event) => onAt(event.clientX),
        () => setDragged(true),
      )}
      onPointerUp={() => setDragged(false)}
      onPointerCancel={() => setDragged(false)}
    >
      {isDragged && <span className={styles.bubble}>{text}</span>}
    </span>
  );
}

// The line at the channel that the map shows
export function NowLine({ x, height }: { x: number; height: number }) {
  return <line className={styles.now} x1={x} x2={x} y2={height} />;
}
