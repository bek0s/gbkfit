// The two ways to give a file of data, each copying it into the project:
// a file of the workspace of the server (import), or one of this computer
// (upload). useFileSource gives the actions and what they show (the
// progress, a failure, and the dialog that picks a file of the
// workspace), for a caller that places them (e.g. in a popover, see
// FileEditor).
import { useRef, useState, type ReactNode } from 'react';
import { useCopyDataFile } from '@/entities/dataset/files';
import { Failure, Note } from '@/shared/ui/state/Note';
import { FilePicker } from './FilePicker';

export interface FileSource {
  fromWorkspace: () => void;
  fromComputer: () => void;
  // The progress or the failure of a copy (none: nothing to say)
  status: ReactNode;
  // What the actions need in the page: the input of files, the dialog
  hidden: ReactNode;
}

// (onFile: takes the copy of the last file chosen, once it is made; title:
// that of the dialog, e.g. 'Choose data file')
export function useFileSource(
  project: string,
  onFile: (path: string) => void,
  title = 'Choose file',
): FileSource {
  const [picking, setPicking] = useState(false);
  // The fraction of a file of this computer that is sent
  const [sent, setSent] = useState(0);
  const copying = useCopyDataFile(project, setSent);
  // (what takes the copy, as it is once that is made: what it changes can
  // have been edited while the file was copied)
  const latest = useRef(onFile);
  latest.current = onFile;
  const copy = (from: string | File) => {
    setSent(0);
    copying.mutate(from, { onSuccess: (file) => latest.current(file) });
  };
  const input = useRef<HTMLInputElement>(null);
  const status = copying.isPending ? (
    <Note inline>
      {copying.variables instanceof File
        ? `Uploading ${Math.round(100 * sent)}%`
        : 'Copying into the project…'}
    </Note>
  ) : copying.error ? (
    <Failure inline>{copying.error.message}</Failure>
  ) : null;
  const hidden = (
    <>
      {/* (the endings the dialog of files offers: a hint, by the last
      ending of a name, e.g. .gz of .fits.gz; the server refuses the files
      GBKFIT does not read, saying so) */}
      <input
        ref={input}
        type="file"
        accept=".fits,.fit,.fts,.gz"
        hidden
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = '';
          if (file) copy(file);
        }}
      />
      {picking && (
        <FilePicker
          title={title}
          onClose={() => setPicking(false)}
          onChoose={(path) => {
            setPicking(false);
            copy(path);
          }}
        />
      )}
    </>
  );
  return {
    fromWorkspace: () => setPicking(true),
    fromComputer: () => input.current?.click(),
    status,
    hidden,
  };
}
