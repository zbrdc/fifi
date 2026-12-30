/**
 * The devDependencies stay exactly typescript and vite: the unit tests
 * get the Node built-ins they import from these minimal ambient
 * declarations instead.
 */

/** Node's `setImmediate`: runs its function in a task of its own, once the microtasks are done. */
declare function setImmediate(run: () => void): void;

declare module "node:test" {
  export function test(name: string, fn: () => void | Promise<void>): void;
  export function test(name: string, options: { timeout?: number }, fn: () => void | Promise<void>): void;
}

declare module "node:assert" {
  export function strictEqual(actual: unknown, expected: unknown, message?: string): void;
  export function deepStrictEqual(actual: unknown, expected: unknown, message?: string): void;
  export function ok(value: unknown, message?: string): void;
  export function notStrictEqual(actual: unknown, expected: unknown, message?: string): void;
  export function throws(fn: () => unknown, expected?: RegExp | ((err: unknown) => boolean), message?: string): void;
  export function rejects(
    promise: Promise<unknown>,
    error?: RegExp | ((err: unknown) => boolean) | (new (...args: never[]) => Error),
    message?: string
  ): Promise<void>;
}

declare module "node:fs" {
  /** Reads one whole file; `path` may be a `file:` URL. */
  export function readFileSync(path: string | URL, encoding: "utf8"): string;
}
