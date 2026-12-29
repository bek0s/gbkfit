// What is marked on the plot of a spectrum: bands of its channels, a width at a
// level, and the channel shown elsewhere.
import { useState } from 'react';
import type { Width } from '@/shared/lib/contour';
import { handleProps } from '@/shared/ui/hooks/drag';
import { AxisText } from './Axes';
import styles from './ChannelMarks.module.css';
import { useChannelPlaces, type Band } from './channels';

// The channels out of a band, dimmed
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

// The edges of a band, e.g. of a crop
export function BandEdges({ band }: { band: Band }) {
  const { height, edgesOf } = useChannelPlaces();
  return edgesOf(band).map((x, i) => (
    <line key={i} className={styles.edge} x1={x} x2={x} y2={height} />
  ));
}

// A width at a level, e.g. at half the peak, and what is said of it at its end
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

// The line of the channel shown elsewhere, if it is among those shown here
export function ChannelLine({ channel }: { channel: number }) {
  const { shown, height, xOf } = useChannelPlaces();
  if (channel < shown[0] || channel > shown[1]) return null;
  return <NowLine x={xOf(channel)} height={height} />;
}

// What moves that line, over the plot: a grip at its top, or, if it is out of the
// channels shown, an arrow at the edge that it is beyond, which shows it
export function ChannelGrip({
  channel,
  text,
  onScrub,
  onReveal,
}: {
  channel: number;
  // What names the channel as it is dragged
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

// A grip at the top of a line of a plot, which a drag moves to where the pointer
// is on the screen; what it is at shows as it is dragged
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

// The line down a plot at the channel shown elsewhere
export function NowLine({ x, height }: { x: number; height: number }) {
  return <line className={styles.now} x1={x} x2={x} y2={height} />;
}
