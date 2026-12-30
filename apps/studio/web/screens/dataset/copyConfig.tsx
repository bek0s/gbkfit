// The menu entry that copies the options of a dataset to the clipboard, and the text that then
// appears in the status bar for a moment. The options are copied as the YAML of the file of the
// piece, which a configuration for the command line can contain.
import { useDebouncedCallback } from '@mantine/hooks';
import { useState, type ReactNode } from 'react';
import { usePieceText } from '@/entities/piece/queries';
import type { MenuEntry } from '@/shared/ui/overlay/entries';
import { InSlot } from '@/shared/ui/slots';

// How long the text is in the status bar, in ms
const SAID_MS = 2500;

export function useCopyConfig(options: Record<string, unknown> | undefined): {
  entries: MenuEntry[];
  said: ReactNode;
} {
  const text = usePieceText();
  const [said, setSaid] = useState<string | null>(null);
  // Counts from the last copy, so that a second copy is said for as long as the first
  const endLater = useDebouncedCallback(() => setSaid(null), SAID_MS);
  const copy = async (of: Record<string, unknown>) => {
    const say = (what: string) => {
      setSaid(what);
      endLater();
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
    said: said && <InSlot name="readout">{said}</InSlot>,
  };
}
