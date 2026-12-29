// The one way of the page to the API of the server, whose contract
// (../server/openapi.json) says what each call takes and answers: its types
// are made from it (npm run api). And the token of the server: its link
// has it (?token=...), the page takes it out of the address, keeps it for
// the tab, and sends it with every call.
import type { ArrayEntry, ErrorInfo, paths } from './contract';

const ROOT = '/api/v1';
const JSON_TYPE = 'application/json';
const BYTES_TYPE = 'application/octet-stream';
const ARRAYS_TYPE = 'application/vnd.gbkfit.arrays';
const ERROR_TYPE = 'application/problem+json';

type Method = 'get' | 'put' | 'post' | 'patch' | 'delete';
type PathOf<M extends Method> = {
  [P in keyof paths]: paths[P] extends { [K in M]: object } ? P : never;
}[keyof paths];
type OperationOf<P extends keyof paths, M extends Method> = M extends keyof paths[P]
  ? paths[P][M]
  : never;

// What a change is based on that is for whatever is there now
export const ANY = '*';

// The body of a call: a file as it is, or a value
type BodyOf<C> = C extends { [BYTES_TYPE]: unknown } ? Blob : C[keyof C];

// What a call takes, as the contract has it: the names in its path, its
// query and its body; and of a change, the revision of what it is based on,
// as it was read (or ANY)
type Given<O> = (O extends { parameters: { path: infer V } } ? { path: V } : unknown) &
  (O extends { parameters: { query: infer V } }
    ? { query: V }
    : O extends { parameters: { query?: infer V } }
      ? { query?: V }
      : unknown) &
  (O extends { requestBody: { content: infer C } }
    ? { body: BodyOf<C> }
    : O extends { requestBody?: { content: infer C } }
      ? { body?: BodyOf<C> }
      : unknown) &
  (O extends { parameters: { header: { 'if-match': string } } } ? { basedOn: string } : unknown) & {
    signal?: AbortSignal;
  };

// The same, of whatever call
interface Parts {
  path?: Record<string, unknown>;
  query?: Record<string, unknown>;
  body?: unknown;
  basedOn?: string;
  signal?: AbortSignal;
}

// What is given to a call: nothing, if it takes nothing
type Args<O> = object extends Given<O> ? [given?: Given<O>] : [given: Given<O>];

// An answer of arrays: what it says of them, and these by their names (views
// of the bytes of the answer, not copies)
export interface Header {
  dtype: '<f4' | '<f8';
  arrays: ArrayEntry[];
}
export interface Frame<H extends Header> {
  header: H;
  arrays: ReadonlyMap<string, H['dtype'] extends '<f8' ? Float64Array : Float32Array>;
}

// An array of an answer that has it, with its shape, as numpy has it
export const arrayIn = <H extends Header>({ header, arrays }: Frame<H>, name: string) => ({
  values: arrays.get(name)!,
  shape: header.arrays.find((entry) => entry.name === name)!.shape,
});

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
  : Content<O> extends { [ARRAYS_TYPE]: infer H extends Header }
    ? Frame<H>
    : Content<O> extends { [JSON_TYPE]: infer V }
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

// The address of what an operation answers, with the token, for what cannot
// send headers (the events, a link)
export function tokenUrl<P extends PathOf<'get'>>(
  path: P,
  ...[given]: Args<OperationOf<P, 'get'>>
): string {
  const { path: names = {}, query = {} } = (given ?? {}) as Parts;
  const url = new URL(urlOf(path, names, query), window.location.href);
  url.searchParams.set('token', token);
  return url.toString();
}

// Ask the server, with what the operation takes; resolves to its answer
// (undefined: it has none)
export async function call<M extends Method, P extends PathOf<M>>(
  method: M,
  path: P,
  ...[given]: Args<OperationOf<P, M>>
): Promise<Answer<OperationOf<P, M>>> {
  const parts = (given ?? {}) as Parts;
  const { url, ...sent } = sentOf(path, parts);
  const response = await fetch(url, {
    method: method.toUpperCase(),
    ...sent,
    signal: parts.signal ?? null,
  }).catch((error: unknown) => {
    // (no answer is a TypeError in the words of the browser)
    throw error instanceof TypeError ? new Error('Not connected to the server') : error;
  });
  const type = response.headers.get('Content-Type') ?? '';
  if (!response.ok) throw errorOf(type, await response.text(), response);
  return (await contentOf(type, response)) as Answer<OperationOf<P, M>>;
}

// Ask the server as `call` does, by a POST that sends a file, telling the
// fraction sent. (A request of XMLHttpRequest, as fetch does not say what it
// has sent.)
export function upload<P extends PathOf<'post'>>(
  path: P,
  given: Given<OperationOf<P, 'post'>>,
  onProgress: (fraction: number) => void,
): Promise<Answer<OperationOf<P, 'post'>>> {
  const { url, headers, body } = sentOf(path, given as Parts);
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open('POST', url);
    for (const [name, value] of headers) request.setRequestHeader(name, value);
    request.upload.onprogress = (event) =>
      event.lengthComputable && onProgress(event.loaded / event.total);
    request.onload = () => {
      const type = request.getResponseHeader('Content-Type') ?? '';
      if (request.status < 300) resolve(JSON.parse(request.responseText));
      else reject(errorOf(type, request.responseText, request));
    };
    request.onerror = () => reject(new Error('the file could not be sent'));
    request.send(body);
  });
}

// What a call sends, and where: a file as it is, any other body as JSON
function sentOf(path: string, { path: names = {}, query = {}, body, basedOn }: Parts) {
  const headers = new Headers({ Authorization: `Bearer ${token}` });
  if (body !== undefined)
    headers.set('Content-Type', body instanceof Blob ? BYTES_TYPE : JSON_TYPE);
  if (basedOn !== undefined) headers.set('If-Match', basedOn === ANY ? ANY : `"${basedOn}"`);
  return {
    url: urlOf(path, names, query),
    headers,
    body: body === undefined ? null : body instanceof Blob ? body : JSON.stringify(body),
  };
}

// What a response has, by its type: a value, arrays, or a file.
// (One without content, 204, has a type all the same.)
function contentOf(type: string, response: Response): Promise<unknown> | undefined {
  if (response.status === 204) return undefined;
  if (type.startsWith(JSON_TYPE)) return response.json();
  return type === ARRAYS_TYPE ? response.arrayBuffer().then(readFrame) : response.blob();
}

// An answer of arrays (see the server's processes/arrays.py): the length of
// its header (4 bytes), the header, and the values of the arrays
function readFrame(buffer: ArrayBuffer): Frame<Header> {
  const start = 4 + new DataView(buffer).getUint32(0, true);
  const text = new TextDecoder().decode(new Uint8Array(buffer, 4, start - 4));
  const header = JSON.parse(text) as Header;
  const Values = header.dtype === '<f8' ? Float64Array : Float32Array;
  const arrays = header.arrays.map(({ name, shape, offset }) => {
    const size = shape.reduce((product, n) => product * n, 1);
    return [name, new Values(buffer, start + offset, size)] as const;
  });
  return { header, arrays: new Map(arrays) } as Frame<Header>;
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
  type: string,
  text: string,
  { status, statusText }: { status: number; statusText: string },
): Error {
  return type === ERROR_TYPE
    ? new ApiError(JSON.parse(text) as ErrorInfo)
    : new Error(`${status} ${statusText}`);
}
