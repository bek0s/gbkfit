// The two ways to give a file of data, each copying it into the project:
// a file of the workspace of the server (import), or one of this computer
// (upload). useFileSource gives the actions and what they show (the
// progress, a failure, and the dialog that picks a file of the
// workspace), for a caller that places them (e.g. in a popover, see
// FileEditor).
import { useRef, useState, type ReactNode } from 'react';
import { useImportDataFile } from '@/entities/dataset/files';
import { upload } from '@/shared/api/client';
import { Failure, Note } from '@/shared/ui/state/Note';
import { FilePicker } from './FilePicker';

export interface FileSource {
  fromWorkspace: () => void;
  fromComputer: () => void;
  // Whether a file is being copied
  busy: boolean;
  // The progress or the failure of a copy (none: nothing to say)
  status: ReactNode;
  // What the actions need in the page: the input of files, the dialog
  hidden: ReactNode;
}

// (title: that of the dialog, e.g. 'Choose data file')
export function useFileSource(
  project: string,
  onFile: (path: string) => void,
  title = 'Choose file',
): FileSource {
  const importing = useImportDataFile(project);
  const [picking, setPicking] = useState(false);
  // The fraction of the file sent while uploading, and why it failed
  const [sent, setSent] = useState<number | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const send = (file: File) => {
    setFailure(null);
    importing.reset();
    setSent(0);
    const sending = { path: { name: file.name }, query: { project }, body: file };
    upload('/uploads/{name}', sending, setSent)
      .then((kept) => onFile(kept.file))
      .catch((error: Error) => setFailure(error.message))
      .finally(() => setSent(null));
  };
  const error = failure ?? importing.error?.message;
  const status =
    sent !== null ? (
      <Note inline>Uploading {Math.round(100 * sent)}%</Note>
    ) : importing.isPending ? (
      <Note inline>Copying into the project…</Note>
    ) : error ? (
      <Failure inline>{error}</Failure>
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
          if (file) send(file);
        }}
      />
      {picking && (
        <FilePicker
          title={title}
          onClose={() => setPicking(false)}
          onChoose={(path) => {
            setPicking(false);
            setFailure(null);
            importing.mutate(path, { onSuccess: onFile });
          }}
        />
      )}
    </>
  );
  return {
    fromWorkspace: () => setPicking(true),
    fromComputer: () => input.current?.click(),
    busy: sent !== null || importing.isPending,
    status,
    hidden,
  };
}
