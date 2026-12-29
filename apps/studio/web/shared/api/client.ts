// The one way of the page to the API of the server, whose contract
// (../server/openapi.json) says what each call takes and answers: its types
// are made from it (npm run api). And the token of the server: its link
// has it (?token=...), the page takes it out of the address, keeps it for
// the tab, and sends it with every call.
import type { ErrorInfo, paths } from './contract';

const ROOT = '/api/v1';
const JSON_TYPE = 'application/json';
const TEXT_TYPE = 'text/plain';
const FRAME_TYPE = 'application/octet-stream';
const ERROR_TYPE = 'application/problem+json';

type Method = 'get' | 'put' | 'post' | 'patch' | 'delete';
type PathOf<M extends Method> = {
  [P in keyof paths]: paths[P] extends { [K in M]: object } ? P : never;
}[keyof paths];
type OperationOf<P extends keyof paths, M extends Method> = M extends keyof paths[P]
  ? paths[P][M]
  : never;

// What a call takes, as the contract has it: the names in its path, its
// query and its body
type Given<O> = (O extends { parameters: { path: infer V } } ? { path: V } : unknown) &
  (O extends { parameters: { query: infer V } }
    ? { query: V }
    : O extends { parameters: { query?: infer V } }
      ? { query?: V }
      : unknown) &
  (O extends { requestBody: { content: infer C } }
    ? { body: C[keyof C] }
    : O extends { requestBody?: { content: infer C } }
      ? { body?: C[keyof C] }
      : unknown) & {
    signal?: AbortSignal;
  };

type Content<O> = O extends { responses: infer R }
  ? {
      [S in keyof R]: S extends 200 | 201 | 202
        ? R[S] extends { content: infer C }
          ? C
          : never
        : never;
    }[keyof R]
  : never;
type Answer<O> = [Content<O>] extends [never]
  ? undefined
  : Content<O> extends { [FRAME_TYPE]: unknown }
    ? ArrayBuffer
    : Content<O> extends { [JSON_TYPE]: infer V } | { [TEXT_TYPE]: infer V }
      ? V
      : Blob;

// Why the server did not do what a call asked: its type (e.g. 'not-found')
// and its problems, for the page; its message, for people
export class ApiError extends Error {
  readonly info: ErrorInfo;

  constructor(info: ErrorInfo) {
    super(info.detail);
    this.info = info;
  }
}

const TOKEN_KEY = 'gbkfit-token';
let token = '';

export function takeToken(): void {
  const url = new URL(window.location.href);
  const given = url.searchParams.get('token');
  try {
    if (given !== null) sessionStorage.setItem(TOKEN_KEY, given);
    token = sessionStorage.getItem(TOKEN_KEY) ?? '';
  } catch {
    // (no storage: the token lasts as long as the page)
    token = given ?? token;
  }
  if (given !== null) {
    url.searchParams.delete('token');
    window.history.replaceState(null, '', url);
  }
}

// The address of a path of the API with the token, for what cannot send
// headers (the events, a link)
export function tokenUrl(path: string): string {
  const url = new URL(ROOT + path, window.location.href);
  url.searchParams.set('token', token);
  return url.toString();
}

// Ask the server, with what the operation takes; resolves to its answer
// (undefined: it has none)
export async function call<M extends Method, P extends PathOf<M>>(
  method: M,
  path: P,
  ...[given]: object extends Given<OperationOf<P, M>>
    ? [given?: Given<OperationOf<P, M>>]
    : [given: Given<OperationOf<P, M>>]
): Promise<Answer<OperationOf<P, M>>> {
  const {
    path: names = {},
    query = {},
    body,
    signal,
  } = (given ?? {}) as {
    path?: Record<string, unknown>;
    query?: Record<string, unknown>;
    body?: unknown;
    signal?: AbortSignal;
  };
  const isText = typeof body === 'string';
  const headers = new Headers({ Authorization: `Bearer ${token}` });
  if (body !== undefined) headers.set('Content-Type', isText ? TEXT_TYPE : JSON_TYPE);
  const response = await fetch(urlOf(path, names, query), {
    method: method.toUpperCase(),
    headers,
    body: body === undefined ? null : isText ? body : JSON.stringify(body),
    signal: signal ?? null,
  }).catch((error: unknown) => {
    // (no answer is a TypeError in the words of the browser)
    throw error instanceof TypeError ? new Error('Not connected to the server') : error;
  });
  const type = response.headers.get('Content-Type') ?? '';
  if (!response.ok) throw errorOf(type, await response.text(), response);
  return (await contentOf(type, response)) as Answer<OperationOf<P, M>>;
}

// What a response has, by its type: a value, a text, arrays, or a file.
// (One without content, 204, has a type all the same.)
function contentOf(type: string, response: Response): Promise<unknown> | undefined {
  if (response.status === 204) return undefined;
  if (type.startsWith(JSON_TYPE)) return response.json();
  if (type.startsWith(TEXT_TYPE)) return response.text();
  return type === FRAME_TYPE ? response.arrayBuffer() : response.blob();
}

function urlOf(
  path: string,
  names: Record<string, unknown>,
  query: Record<string, unknown>,
): string {
  const named = path.replace(/\{(\w+)\}/g, (_, name: string) =>
    encodeURIComponent(String(names[name])),
  );
  const asked = new URLSearchParams();
  for (const [name, value] of Object.entries(query)) {
    if (value === undefined || value === null) continue;
    for (const each of Array.isArray(value) ? value : [value]) asked.append(name, String(each));
  }
  return asked.size > 0 ? `${ROOT}${named}?${asked}` : `${ROOT}${named}`;
}

// The error of a response: that of the server, or the status of what
// stands before it (e.g. a proxy)
function errorOf(
  type: string | null,
  text: string,
  { status, statusText }: { status: number; statusText: string },
): Error {
  return type === ERROR_TYPE
    ? new ApiError(JSON.parse(text) as ErrorInfo)
    : new Error(`${status} ${statusText}`);
}

// Send a file of this computer into a project (see the server's
// /uploads), reporting the fraction sent; resolves to the path of the
// file. (A request of XMLHttpRequest, as fetch does not report what it
// has sent.)
export function upload(
  project: string,
  file: File,
  onProgress: (fraction: number) => void,
): Promise<string> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open('POST', urlOf('/uploads', {}, { project, name: file.name }));
    request.setRequestHeader('Authorization', `Bearer ${token}`);
    request.setRequestHeader('Content-Type', 'application/octet-stream');
    request.upload.onprogress = (event) =>
      event.lengthComputable && onProgress(event.loaded / event.total);
    request.onload = () => {
      if (request.status === 201) resolve(JSON.parse(request.responseText) as string);
      else
        reject(errorOf(request.getResponseHeader('Content-Type'), request.responseText, request));
    };
    request.onerror = () => reject(new Error('the file could not be sent'));
    request.send(file);
  });
}
