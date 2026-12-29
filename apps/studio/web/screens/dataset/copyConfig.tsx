// Copies the options of a dataset to the clipboard, as the project writes
// its piece (the YAML a configuration of the command line takes): the entry
// of a menu that does, and what says that it did, for a moment, in the bar
// at the foot.
import { useState, type ReactNode } from 'react';
import { usePieceText } from '@/entities/piece/queries';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { InPlace } from '@/shared/ui/slots';

export function useCopyConfig(options: Record<string, unknown> | undefined): {
  entries: MenuEntry[];
  said: ReactNode;
} {
  const text = usePieceText();
  const [said, setSaid] = useState<string | null>(null);
  const copy = async (of: Record<string, unknown>) => {
    const say = (what: string) => {
      setSaid(what);
      window.setTimeout(() => setSaid(null), 2500);
    };
    try {
      await navigator.clipboard.writeText(await text.mutateAsync(of));
      say('Config copied');
    } catch (error) {
      say(`Not copied: ${(error as Error).message}`);
    }
  };
  return {
    entries: options ? [{ label: 'Copy config', onClick: () => void copy(options) }] : [],
    said: said && <InPlace name="readout">{said}</InPlace>,
  };
}
