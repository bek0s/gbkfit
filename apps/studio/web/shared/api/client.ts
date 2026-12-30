// Calls to the API of the server. The types of the calls and the answers are generated from the
// contract ../server/openapi.json (npm run api). Every call sends the token of the server. The page
// gets the token from the link that the server prints (?token=...), removes it from the address,
// and keeps it for the tab.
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

// The `basedOn` of a change that is made whatever the revision on the server is
export const ANY = '*';

// The body of a call: a file, or a value that is sent as JSON
type BodyOf<C> = C extends { [BYTES_TYPE]: unknown } ? Blob : C[keyof C];

// What a call must be given, from the contract: the names in its path, its query and its body. A
// change is also given the revision that it is based on, or ANY.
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
  (O extends { parameters: { header: { 'if-match': string } } } ? { basedOn: string } : unknown);

// The same without the types of a particular call
interface Parts {
  path?: Record<string, unknown>;
  query?: Record<string, unknown>;
  body?: unknown;
  basedOn?: string;
}

// Stops the call when the signal is aborted
interface GivenUp {
  signal?: AbortSignal;
}

// The arguments of a call. They can be left out if the call needs nothing.
type Args<O> = object extends Given<O> ? [given?: Given<O> & GivenUp] : [given: Given<O> & GivenUp];

// The arrays of an answer, by the type of their values as numpy names it
const ARRAYS = { '<f4': Float32Array, '<f8': Float64Array, '|u1': Uint8Array };

// An answer with arrays: the header that describes the arrays, and the arrays by their names. The
// arrays are views of the bytes of the answer, not copies.
export interface Header {
  dtype: keyof typeof ARRAYS;
  arrays: ArrayEntry[];
}
export interface Frame<H extends Header> {
  header: H;
  arrays: ReadonlyMap<string, InstanceType<(typeof ARRAYS)[H['dtype']]>>;
}

// An array of an answer by its name, and its shape as in numpy. The answer must have the array.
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

// The server's refusal of a call. The message is for the user. `info` also has a type, e.g.
// 'not-found', and a list of problems, for the page to use.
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
    // The browser refuses the storage, so the token lasts only as long as the page
    token = given ?? token;
  }
  if (given !== null) {
    url.searchParams.delete('token');
    window.history.replaceState(null, '', url);
  }
}

// The URL of an operation with the token in it, for the uses that cannot send headers: the stream
// of events, and links
export function tokenUrl<P extends PathOf<'get'>>(
  path: P,
  ...[given]: Args<OperationOf<P, 'get'>>
): string {
  const { path: names = {}, query = {} } = (given ?? {}) as Parts;
  const url = new URL(urlOf(path, names, query), window.location.href);
  url.searchParams.set('token', token);
  return url.toString();
}

// Call an operation of the server. The result is undefined if the operation has no answer.
export async function call<M extends Method, P extends PathOf<M>>(
  method: M,
  path: P,
  ...[given]: Args<OperationOf<P, M>>
): Promise<Answer<OperationOf<P, M>>> {
  const parts = (given ?? {}) as Parts & GivenUp;
  const { url, ...sent } = sentOf(path, parts);
  const response = await fetch(url, {
    method: method.toUpperCase(),
    ...sent,
    signal: parts.signal ?? null,
  }).catch((error: unknown) => {
    // fetch throws a TypeError, with a message of the browser, when there is no answer
    throw error instanceof TypeError ? new Error('Not connected to the server') : error;
  });
  const type = response.headers.get('Content-Type') ?? '';
  if (!response.ok) throw errorOf(type, await response.text(), response);
  return (await contentOf(type, response)) as Answer<OperationOf<P, M>>;
}

// Send a file by a POST and report the sent fraction. This uses XMLHttpRequest because fetch does
// not report its progress.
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

// The URL, the headers and the body of a call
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

// The content of a response, read by its type: a value, arrays, or a file
function contentOf(type: string, response: Response): Promise<unknown> | undefined {
  if (response.status === 204) return undefined;
  if (type.startsWith(JSON_TYPE)) return response.json();
  return type === ARRAYS_TYPE ? response.arrayBuffer().then(readFrame) : response.blob();
}

// Read an answer with arrays, as the server's arrays.py lays it out: the length of the header in 4
// bytes, the header, and the values of the arrays
function readFrame(buffer: ArrayBuffer): Frame<Header> {
  const start = 4 + new DataView(buffer).getUint32(0, true);
  const text = new TextDecoder().decode(new Uint8Array(buffer, 4, start - 4));
  const header = JSON.parse(text) as Header;
  const Values = ARRAYS[header.dtype];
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

// The error of a failed response. A proxy before the server can also refuse a call; then only the
// status is known.
function errorOf(
  type: string,
  text: string,
  { status, statusText }: { status: number; statusText: string },
): Error {
  return type === ERROR_TYPE
    ? new ApiError(JSON.parse(text) as ErrorInfo)
    : new Error(`${status} ${statusText}`);
}
