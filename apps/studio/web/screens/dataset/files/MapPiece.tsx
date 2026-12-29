import { useCallback, useState, type ReactNode } from 'react';
import { RemoveButton } from '@/shared/ui/button/RemoveButton';
import { FoldScope } from '@/shared/ui/sheet/fold';
import { Piece, PieceBody, PieceHead } from '@/shared/ui/sheet/Piece';
import { useSeverityWithin } from '@/shared/ui/state/ProblemsProvider';
import type { OtherMap } from './itemData';

// A map of a dataset of maps, a piece that folds to a line with the array or the file
// of its data. Folded, it is marked by the worst of the problems of its rows, which
// unfold it as they are shown.
export function MapPiece({
  id,
  colour,
  map: { name, array, file },
  onRemove,
  children,
}: {
  id: string;
  colour: string;
  map: OtherMap;
  onRemove?: () => void;
  children: ReactNode;
}) {
  const [isOpen, setOpen] = useState(true);
  const unfold = useCallback(() => setOpen(true), []);
  const severity = useSeverityWithin(id);
  return (
    <Piece colour={colour}>
      <PieceHead
        kind="map"
        name={name}
        summary={array?.name || file?.split('/').pop() || '–'}
        open={isOpen}
        severity={isOpen ? null : severity}
        onFold={() => setOpen(!isOpen)}
        end={onRemove && <RemoveButton label={`Remove ${name.toLowerCase()}`} onClick={onRemove} />}
      />
      <PieceBody hidden={!isOpen}>
        <FoldScope id={id} open={unfold}>
          {children}
        </FoldScope>
      </PieceBody>
    </Piece>
  );
}
