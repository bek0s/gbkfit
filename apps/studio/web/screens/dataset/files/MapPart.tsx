import { useCallback, useState, type ReactNode } from 'react';
import { RemoveButton } from '@/shared/ui/button/RemoveButton';
import { FoldScope } from '@/shared/ui/sheet/fold';
import { Part, PartBody, PartHead } from '@/shared/ui/sheet/Part';
import { useSeverityWithin } from '@/shared/ui/state/ProblemsProvider';
import type { OtherMap } from './itemData';

// A map of a dataset of moment maps, as a part that folds to one line. The line has the array or
// the file of the data, and a sign for the worst problem of the rows. The part unfolds when the
// user follows a problem to one of its rows.
export function MapPart({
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
    <Part colour={colour}>
      <PartHead
        kind="map"
        name={name}
        summary={array?.name || file?.split('/').pop() || '–'}
        open={isOpen}
        severity={isOpen ? null : severity}
        onFold={() => setOpen(!isOpen)}
        end={onRemove && <RemoveButton label={`Remove ${name.toLowerCase()}`} onClick={onRemove} />}
      />
      <PartBody hidden={!isOpen}>
        <FoldScope id={id} open={unfold}>
          {children}
        </FoldScope>
      </PartBody>
    </Part>
  );
}
