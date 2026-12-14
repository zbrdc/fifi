import { test } from "node:test";
import { deepStrictEqual, ok, strictEqual, throws } from "node:assert";
import { ChatState, type ChatStorage, type Opened } from "./chatstate.js";
import { newChatRecord, newUiMessage, type ChatRecord } from "./store.js";

type Outcome = "ok" | "fail";

interface Op {
  kind: "get" | "put" | "list" | "update" | "delete";
  id: string | null;
  seq: number;
  /** For a list: the list request whose read this is. */
  listCall?: number;
  /** For an update: the change the model asked storage to make. */
  change?: (chat: ChatRecord) => ChatRecord;
  /** For a put: the record the model handed storage, and what it held when it did. */
  record?: ChatRecord;
  value?: ChatRecord;
  settle(outcome: Outcome): void;
}

/** Which list request a storage read belongs to, even when the model makes the call after a
 *  turn of its own or on a timer: the context of the request follows its asynchronous work.
 *  The test reads Node's context store at run time, so no test-only module declaration enters
 *  the app's type checking. */
interface ListContext<T> {
  getStore(): T | undefined;
  run<R>(store: T, callback: () => R): R;
}
const AsyncLocalStorageClass = (globalThis as unknown as {
  process: { getBuiltinModule(name: string): { AsyncLocalStorage: new () => ListContext<number> } };
}).process.getBuiltinModule("node:async_hooks").AsyncLocalStorage;
const listContext: ListContext<number> = new AsyncLocalStorageClass();

const clone = <T>(value: T): T => structuredClone(value);

/** What a value is, key order and all: two records are the same when this is the same. */
const canonical = (value: unknown): string => {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value !== null && typeof value === "object") {
    const record = value as Record<string, unknown>;
    return `{${Object.keys(record).sort().map((key) => `${JSON.stringify(key)}:${canonical(record[key])}`).join(",")}}`;
  }
  return String(JSON.stringify(value));
};

/** What the harness has seen happen: a storage operation made or ended, or a call of the model
 *  that has answered. A wait runs every task the model scheduled and sees what happened; when no
 *  task is left and no call is outstanding, nothing more can happen until the test acts. */
let seen = 0;
/** How many calls of the model have been made and have not answered yet. */
let outstanding = 0;
/** How many storage operations have been made and have not ended yet. */
let inFlight = 0;

/** Starts the counts afresh: a run that failed part of the way through must not leave what it
 *  had not answered behind for the next one. */
function reset(): void {
  seen = 0;
  outstanding = 0;
  inFlight = 0;
}

/** Counts every call of the model that answers, and the calls that have not answered yet, so
 *  that a wait can tell what the model has done and what it still owes. */
function watch(state: ChatState): ChatState {
  for (const name of ["save", "open", "list", "rename", "deleteChat"] as const) {
    const call = state[name].bind(state) as (...args: unknown[]) => Promise<unknown>;
    (state as unknown as Record<string, unknown>)[name] = (...args: unknown[]) => {
      outstanding += 1;
      return call(...args).finally(() => {
        outstanding -= 1;
        seen += 1;
      });
    };
  }
  return state;
}

/**
 * Storage that does nothing until the test says so. An operation that is made is held until
 * it is ended; ending it writes (or reads) and only then answers, and ending it with `fail`
 * writes nothing and answers with an error, as a transaction that aborts does. One store:
 * an operation on a chat can end only after the ones made on that chat before it.
 */
class FakeStorage implements ChatStorage {
  readonly rows = new Map<string, ChatRecord>();
  /** Every operation that has been made and has not ended yet, in the order they were made. */
  readonly open: Op[] = [];
  /** Every operation that has ended, with what it answered. */
  readonly log: { op: Op; kind: Op["kind"]; id: string | null; result: unknown }[] = [];
  /** What was found wrong with what the model asked of storage. */
  readonly problems: string[] = [];
  /** What the model says about a chat when an operation on it is made. */
  isDead: (id: string) => boolean = () => false;
  /** Called with every operation as it is made, before anything is answered. */
  onMade: (op: Op) => void = () => {};
  /** Called with every operation as it ends, with what it answered, before that is told. */
  onEnded: (op: Op, entry: { kind: Op["kind"]; id: string | null; result: unknown }) => void = () => {};
  /** How many operations have been made. */
  seq = 0;

  getChat(id: string): Promise<ChatRecord | undefined> {
    return this.park("get", id, () => clone(this.rows.get(id)));
  }

  putChat(chat: ChatRecord): Promise<unknown> {
    if (this.isDead(chat.id)) this.problems.push("put for a chat that is being deleted: " + chat.id);
    // What a transaction stores: the record as it was when the put was made.
    const value = clone(chat);
    return this.park("put", chat.id, () => {
      this.rows.set(chat.id, value);
      // What the model is handed is a copy: the row storage keeps is storage's own.
      return clone(value);
    }, { record: chat, value });
  }

  listChats(): Promise<ChatRecord[]> {
    const snapshot = clone([...this.rows.values()]);
    const call = listContext.getStore();
    return this.park("list", null, () => snapshot, call === undefined ? {} : { listCall: call });
  }

  updateChat(id: string, change: (chat: ChatRecord) => ChatRecord): Promise<ChatRecord | undefined> {
    return this.park("update", id, () => {
      const current = this.rows.get(id);
      if (current === undefined) return undefined;
      const updated = clone(change(clone(current)));
      this.rows.set(id, updated);
      // As for a put: the row storage keeps is storage's own.
      return clone(updated);
    }, { change });
  }

  deleteChat(id: string): Promise<void> {
    return this.park("delete", id, () => {
      this.rows.delete(id);
      return undefined;
    });
  }

  private park<T>(kind: Op["kind"], id: string | null, apply: () => T, given: Partial<Op> = {}): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      const op: Op = {
        kind,
        id,
        seq: ++this.seq,
        ...given,
        settle: (outcome: Outcome) => {
          const at = this.open.indexOf(op);
          if (at < 0) throw new Error("an operation ended twice: " + kind);
          if (id !== null && this.open.some((earlier, index) => index < at && earlier.id === id)) {
            throw new Error("an operation on " + id + " ran before an earlier one: " + kind);
          }
          this.open.splice(at, 1);
          inFlight -= 1;
          seen += 1;
          if (outcome === "fail") {
            const entry = { op, kind, id, result: "failed" as const };
            this.log.push(entry);
            this.onEnded(op, entry);
            reject(new Error("storage failed"));
            return;
          }
          const result = apply();
          // What the log keeps is a copy of its own, taken when the operation ended: what the
          // model was handed, and may change afterwards, is not what expectations are read from.
          const entry = { op, kind, id, result: clone(result) };
          this.log.push(entry);
          this.onEnded(op, entry);
          resolve(result);
        },
      };
      this.open.push(op);
      inFlight += 1;
      seen += 1;
      this.onMade(op);
    });
  }

  /** The operations that could end now: the oldest one of each chat, and any list. */
  releasable(): Op[] {
    const seen = new Set<string>();
    const out: Op[] = [];
    for (const op of this.open) {
      if (op.id === null) {
        out.push(op);
        continue;
      }
      if (seen.has(op.id)) continue;
      seen.add(op.id);
      out.push(op);
    }
    return out;
  }
}

/** Storage that makes the given calls as timer tasks — every call, unless another set is
 *  given: what an implementation that schedules its storage calls that way gives the model. The
 *  waits of the harness must drive it as they drive storage that is called at once. */
function delayed(storage: FakeStorage, calls = ["getChat", "putChat", "listChats", "updateChat", "deleteChat"]): ChatStorage {
  return new Proxy(storage, {
    get: (target, name) => {
      const member = Reflect.get(target, name) as unknown;
      if (typeof name !== "string" || typeof member !== "function" || !calls.includes(name)) return member;
      return (...args: unknown[]) => {
        return new Promise<void>((resolve) => setTimeout(resolve, 0)).then(() =>
          (member as (...given: unknown[]) => Promise<unknown>).apply(target, args)
        );
      };
    },
  });
}

function world(delay = false, calls?: string[]) {
  reset();
  const storage = new FakeStorage();
  const notices: string[] = [];
  const state = watch(new ChatState(delay ? delayed(storage, calls) : storage, (text) => {
    notices.push(text);
  }));
  storage.isDead = (id) => state.isDead(id);
  return { storage, notices, state };
}

/** A clock the harness owns. The model and the harness schedule their turns on it without
 *  waiting on the wall clock: a timer, however far away, is run when nothing else is left to
 *  run, and a model that makes no call it owes leaves no task and is told so. A test never
 *  rejects a conforming implementation for being slow, and waiting for something that will
 *  never happen does not depend on how long a test watches. */
interface VirtualTask {
  id: number;
  due: number;
  run: () => void;
  cleared: boolean;
}
const globalTimers = globalThis as unknown as {
  setTimeout: (callback: (...args: unknown[]) => void, ms?: number, ...args: unknown[]) => unknown;
  clearTimeout: (handle: unknown) => void;
  setImmediate: (callback: (...args: unknown[]) => void, ...args: unknown[]) => unknown;
  clearImmediate: (handle: unknown) => void;
};
const realSetTimeout = globalTimers.setTimeout;
const realClearTimeout = globalTimers.clearTimeout;
const realSetImmediate = globalTimers.setImmediate;
const realClearImmediate = globalTimers.clearImmediate;
let virtualNow = 0;
let virtualNext = 1;
let virtualTasks: VirtualTask[] = [];

function addVirtualTask(run: () => void, ms = 0): number {
  const id = virtualNext++;
  // A timer callback runs in the asynchronous context of the code that set it, as Node's
  // timers do: a conforming model may call storage.listChats() directly inside a callback.
  const store = listContext.getStore();
  const inContext = store === undefined ? run : () => listContext.run(store, run);
  virtualTasks.push({ id, due: virtualNow + Math.max(0, Number(ms) || 0), run: inContext, cleared: false });
  return id;
}

function clearVirtualTask(handle: unknown): void {
  const task = virtualTasks.find((candidate) => candidate.id === handle);
  if (task !== undefined) task.cleared = true;
}

function installVirtualClock(): void {
  virtualNow = 0;
  virtualNext = 1;
  virtualTasks = [];
  globalTimers.setTimeout = (callback, ms = 0, ...args) => addVirtualTask(() => callback(...args), ms);
  globalTimers.clearTimeout = clearVirtualTask;
  globalTimers.setImmediate = (callback, ...args) => addVirtualTask(() => callback(...args), 0);
  globalTimers.clearImmediate = clearVirtualTask;
}

function uninstallVirtualClock(): void {
  globalTimers.setTimeout = realSetTimeout;
  globalTimers.clearTimeout = realClearTimeout;
  globalTimers.setImmediate = realSetImmediate;
  globalTimers.clearImmediate = realClearImmediate;
}

/** Whether any task on the harness's clock is still waiting. */
const hasVirtualTasks = (): boolean => virtualTasks.some((task) => !task.cleared);

/** Runs the next task of the harness's clock, if one is waiting, and says whether it ran one. */
function runNextTask(): boolean {
  virtualTasks = virtualTasks.filter((task) => !task.cleared);
  let next: VirtualTask | undefined;
  for (const task of virtualTasks) {
    if (next === undefined || task.due < next.due || (task.due === next.due && task.id < next.id)) next = task;
  }
  if (next === undefined) return false;
  virtualTasks = virtualTasks.filter((task) => task !== next);
  virtualNow = Math.max(virtualNow, next.due);
  next.run();
  return true;
}

function withVirtualClock(body: () => Promise<void>): () => Promise<void> {
  return async () => {
    installVirtualClock();
    try {
      await body();
    } finally {
      uninstallVirtualClock();
    }
  };
}

function vtest(name: string, body: () => Promise<void>): void;
function vtest(name: string, options: { timeout?: number }, body: () => Promise<void>): void;
function vtest(name: string, a: { timeout?: number } | (() => Promise<void>), b?: () => Promise<void>): void {
  if (typeof a === "function") test(name, withVirtualClock(a));
  else test(name, a, withVirtualClock(b as () => Promise<void>));
}

/** Every deterministic test is run twice: against storage that is called at once, and against
 *  storage whose every call is made as a timer task, so that the waits of the harness drive an
 *  implementation that schedules its storage calls that way as well. */
const tests = (name: string, body: (w: ReturnType<typeof world>) => Promise<void>): void => {
  for (const delay of [false, true]) {
    test(delay ? name + " (storage calls made as timer tasks)" : name, { timeout: 30_000 }, withVirtualClock(async () => {
      await body(world(delay));
    }));
  }
};

/** Lets everything that is waiting on a promise run, and a turn of the real event loop's own
 *  tasks after it: the model does its work in microtasks, and a promise the harness waits on is
 *  not left behind. Timers are the harness's own, and are run by `runNextTask`. */
const flush = async (): Promise<void> => {
  for (let tick = 0; tick < 64; tick += 1) await Promise.resolve();
  await new Promise<void>((resolve) => realSetImmediate(() => resolve()));
  for (let tick = 0; tick < 8; tick += 1) await Promise.resolve();
};

/** Waits for an answer the model gave, driving the harness's clock while it is awaited: a
 *  conforming model may resolve an answer through a finite timer. An answer that is still
 *  wanted when no task is left was not given. */
async function answered<T>(promise: Promise<T>): Promise<T> {
  let done = false;
  let failed = false;
  let value: T | undefined;
  let failure: unknown;
  promise.then(
    (result) => {
      done = true;
      value = result;
    },
    (err) => {
      done = true;
      failed = true;
      failure = err;
    }
  );
  for (;;) {
    await flush();
    if (done) {
      if (failed) throw failure;
      return value as T;
    }
    if (runNextTask()) {
      await flush();
      continue;
    }
    throw new Error("an answer the model owed was not given and no task was left");
  }
}

/** Lets everything that is waiting run — the model's microtasks and the harness's timers, with
 *  no wall-clock bound — until no model call is under way and no timer is left, or until the
 *  model is waiting for a storage operation the test is holding. A model call that has no
 *  operation in flight and gives no further work is left unanswered. */
const drain = async (): Promise<void> => {
  for (;;) {
    const before = seen;
    await flush();
    if (runNextTask()) {
      await flush();
      continue;
    }
    if (seen !== before) continue;
    if (inFlight > 0) return;
    if (outstanding > 0) throw new Error("the model left a call unanswered");
    return;
  }
};

/** The operation in flight at `index`. */
function at(storage: FakeStorage, index: number): Op {
  const op = storage.open[index];
  if (op === undefined) throw new Error("no operation in flight at " + index);
  return op;
}

/** The kinds of the operations in flight, in the order they were made: waited for, across the
 *  harness's clock and the model's microtasks, until they are what a test expects. No call or
 *  timer is left that could make another operation, so a mismatch is final. */
async function kinds(storage: FakeStorage, expected: Op["kind"][]): Promise<void> {
  for (;;) {
    const before = seen;
    await flush();
    if (runNextTask()) {
      await flush();
      continue;
    }
    if (seen !== before) continue;
    deepStrictEqual(storage.open.map((op) => op.kind), expected);
    return;
  }
}

/** Ends the operation at `index`, once the model has made it. */
async function ends(storage: FakeStorage, index: number, outcome: Outcome): Promise<void> {
  for (;;) {
    const op = storage.open[index];
    if (op !== undefined) {
      op.settle(outcome);
      return;
    }
    const before = seen;
    await flush();
    if (runNextTask()) {
      await flush();
      continue;
    }
    if (seen !== before) continue;
    throw new Error("no operation in flight at " + index);
  }
}

/** Ends an operation of a kind, once the model has made it. */
async function end(storage: FakeStorage, kind: Op["kind"], outcome: Outcome): Promise<void> {
  for (;;) {
    const op = storage.open.find((candidate) => candidate.kind === kind);
    if (op !== undefined) {
      op.settle(outcome);
      return;
    }
    const before = seen;
    await flush();
    if (runNextTask()) {
      await flush();
      continue;
    }
    if (seen !== before) continue;
    throw new Error("storage was not given the " + kind);
  }
}

/** Ends every operation that can end now, oldest first, except those `keep` names, and lets
 *  the model run on after each. What the model still owes is waited for by running all of its
 *  scheduled tasks; a model that leaves a call unanswered is told so. */
async function run(
  storage: FakeStorage,
  keep: (op: Op) => boolean = () => false,
  outcome: Outcome | ((op: Op) => Outcome) = "ok",
  wait: () => Promise<void> = drain,
  patient = true
): Promise<void> {
  for (;;) {
    const next = storage.releasable().find((op) => !keep(op));
    if (next !== undefined) {
      next.settle(typeof outcome === "function" ? outcome(next) : outcome);
      await wait();
      continue;
    }
    if (!patient) return;
    const before = seen;
    await wait();
    if (storage.releasable().some((op) => !keep(op))) continue;
    if (seen !== before) continue;
    return;
  }
}

function chat(id: string, text: string): ChatRecord {
  const record = newChatRecord("fifi-test");
  record.id = id;
  record.title = "chat " + id;
  record.messages.push(newUiMessage("user", text));
  return record;
}

/** A chat that is in storage and that the page holds nothing of. */
async function stored(w: ReturnType<typeof world>, record: ChatRecord): Promise<void> {
  w.state.save(record);
  await drain();
  await run(w.storage);
}

const texts = (record: ChatRecord | null | undefined): string[] =>
  (record?.messages ?? []).map((m) => m.content);

/** What the page is told when a rename was not written because the chat was being deleted. */
const RENAME_KEPT =
  "Could not rename this chat: it was being deleted, so the new title was not saved. It is kept on this page until the chat is saved again.";
const RENAME_MISSING =
  "Could not rename this chat: storage has no copy of it. The new title is kept on this page until the chat is saved again.";

tests("a save has landed only when its transaction has committed, and a failed one keeps the record", async (w) => {
  const a = chat("a", "one");
  const saving = w.state.save(a);
  await drain();
  await kinds(w.storage, ["put"]);
  strictEqual(w.state.heldRecord("a"), a);
  // The list answers while the put is in flight: the record the page holds is listed.
  const listing = w.state.list();
  await drain();
  await end(w.storage, "list", "ok");
  const listed = await answered(listing);
  strictEqual(listed.stored, true);
  strictEqual(listed.chats[0], a);
  // What the put stored is the record as it was when the put was made.
  a.messages.push(newUiMessage("assistant", "written after the put was made"));
  await ends(w.storage, 0, "ok");
  await answered(saving);
  strictEqual(w.state.heldRecord("a"), undefined);
  deepStrictEqual(texts(w.storage.rows.get("a")), ["one"]);
  // A failed save leaves the record with the page and says so.
  const b = chat("b", "one");
  const failing = w.state.save(b);
  await drain();
  await ends(w.storage, 0, "fail");
  await answered(failing);
  deepStrictEqual(w.notices, ["Could not save this chat: storage failed"]);
  strictEqual(w.state.heldRecord("b"), b);
  deepStrictEqual(w.storage.problems, []);
});

tests("the saves of one chat run one after the other, and a read takes its turn among them", async (w) => {
  const one = chat("a", "one");
  const two = chat("a", "two");
  const three = chat("a", "three");
  w.state.save(one);
  w.state.save(two);
  const opening = w.state.open("a");
  w.state.save(three);
  await drain();
  // The second save and the read wait for the first.
  await kinds(w.storage, ["put"]);
  await run(w.storage, (op) => op.kind === "get");
  await kinds(w.storage, ["get"]);
  // What the read saw is what the second save wrote, and the third save comes after it.
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, ["put"]);
  const read = w.storage.log.find((entry) => entry.kind === "get")!.result as ChatRecord;
  deepStrictEqual(texts(read), ["two"]);
  // The open shows the record of the third save, which is ahead of storage.
  const opened = await answered(opening);
  if (opened.kind !== "show") throw new Error("the chat was not shown: " + opened.kind);
  strictEqual(opened.record, three);
  await run(w.storage);
  deepStrictEqual(w.storage.rows.get("a"), three);
  strictEqual(w.state.heldRecord("a"), undefined);
});

tests("a later save is not released when an earlier one lands", async (w) => {
  const first = chat("a", "one");
  const second = chat("a", "two");
  w.state.save(first);
  w.state.save(second);
  await drain();
  await ends(w.storage, 0, "ok");
  await drain();
  strictEqual(w.state.heldRecord("a"), second);
  await run(w.storage);
  strictEqual(w.state.heldRecord("a"), undefined);
  deepStrictEqual(w.storage.rows.get("a"), second);
});

tests("a write of a record does not release it while a later save of the same record is still to come", async (w) => {
  const a = chat("a", "one");
  // A read is in flight: two saves of the record wait for it, one after the other, with
  // another read between them.
  const first = w.state.open("a");
  w.state.save(a);
  const second = w.state.open("a");
  w.state.save(a);
  await drain();
  await kinds(w.storage, ["get"]);
  // The first save takes its turn, and storage is given the record as it is now.
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, ["put"]);
  // The record changes after storage was given the first save.
  a.messages.push(newUiMessage("user", "two"));
  // The first write lands: it carried the record as it was when storage was given it, and the
  // second save, which writes what the record holds now, is still to come.
  await ends(w.storage, 0, "ok");
  await drain();
  deepStrictEqual(texts(w.storage.rows.get("a")!), ["one"]);
  strictEqual(w.state.heldRecord("a"), a);
  await run(w.storage);
  deepStrictEqual(texts(w.storage.rows.get("a")!), ["one", "two"]);
  strictEqual(w.state.heldRecord("a"), undefined);
  await answered(first);
  await answered(second);
});

tests("a write of a record releases it although a save of it that a delete has cancelled is still to come", async (w) => {
  const a = chat("a", "one");
  // A read is in flight: two saves of the record wait for it, one after the other, with
  // another read between them.
  const first = w.state.open("a");
  w.state.save(a);
  const second = w.state.open("a");
  w.state.save(a);
  await drain();
  // The first read ends, and the first save takes its turn: storage is given the record as it
  // is now, which is after the second save was asked for.
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, ["put"]);
  // The delete is asked for while the first write is under way: the second save will not be
  // written.
  const deleting = w.state.deleteChat("a");
  await drain();
  // The first write lands: it carried the record as storage was given it, and the save that
  // is still to come will write nothing, so the page holds the record no longer.
  await ends(w.storage, 0, "ok");
  await drain();
  strictEqual(w.state.heldRecord("a"), undefined);
  // The second read ends, the cancelled save's turn comes, and the delete fails.
  await ends(w.storage, 0, "ok");
  await drain();
  strictEqual(w.state.heldRecord("a"), undefined);
  await ends(w.storage, 0, "fail");
  strictEqual(await answered(deleting), false);
  await answered(first);
  await answered(second);
  deepStrictEqual(texts(w.storage.rows.get("a")!), ["one"]);
});

tests("a list that started while a record was held shows it under a title asked for after the read started", async (w) => {
  const a = chat("a", "one");
  w.state.save(a);
  await drain();
  // The list read starts while the record is held.
  const listing = w.state.list();
  await drain();
  await kinds(w.storage, ["put", "list"]);
  // The save lands: the page holds the record no longer.
  await ends(w.storage, 0, "ok");
  await drain();
  strictEqual(w.state.heldRecord("a"), undefined);
  // A rename is asked for while the chat is being deleted, and the delete fails.
  const deleting = w.state.deleteChat("a");
  await drain();
  const renaming = w.state.rename("a", "New title");
  await drain();
  await kinds(w.storage, ["list", "delete"]);
  await ends(w.storage, 1, "fail");
  strictEqual(await answered(deleting), false);
  await answered(renaming);
  // The rename was not written, and the page is told so.
  strictEqual(w.storage.rows.get("a")!.title, "chat a");
  deepStrictEqual(w.notices, ["Could not delete this chat: storage failed", RENAME_KEPT]);
  // The list answers: it kept the record it held when it started, and shows it under the title
  // the rename gave, though that rename was asked for after the read started.
  await ends(w.storage, 0, "ok");
  const listed = await answered(listing);
  strictEqual(listed.stored, true);
  deepStrictEqual(listed.chats.map((record) => record.id), ["a"]);
  strictEqual(listed.chats[0], a);
  strictEqual(listed.chats[0]!.title, "New title");
});

tests("a save asked for before a rename puts the new title when its turn comes after it, though another save was asked for in between", async (w) => {
  const a = chat("a", "one");
  await stored(w, a);
  // A read is in flight: two saves wait for their turn behind it, each with a record of its own.
  const opening = w.state.open("a");
  await drain();
  w.state.save(a);
  const later = chat("a", "two");
  w.state.save(later);
  await drain();
  await kinds(w.storage, ["get"]);
  // The rename is asked for while both are waiting.
  const renaming = w.state.rename("a", "New title");
  await drain();
  // The read ends: the first save takes its turn. Its record was handed over before the rename,
  // and is not the one the page handed over last: it is put under the new title all the same.
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, ["put"]);
  await ends(w.storage, 0, "ok");
  await drain();
  strictEqual(w.storage.rows.get("a")!.title, "New title");
  deepStrictEqual(texts(w.storage.rows.get("a")!), ["one"]);
  // The second save takes its turn, with the record the page handed over last.
  await kinds(w.storage, ["put"]);
  await ends(w.storage, 0, "ok");
  await drain();
  strictEqual(w.storage.rows.get("a")!.title, "New title");
  deepStrictEqual(texts(w.storage.rows.get("a")!), ["two"]);
  // The rename, asked for after both saves, takes its turn last.
  await kinds(w.storage, ["update"]);
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, []);
  strictEqual(w.state.heldRecord("a"), undefined);
  await answered(opening);
  await answered(renaming);
  deepStrictEqual(w.storage.problems, []);
});

tests("a rename that a delete cancelled tells the page only once the delete has ended, and not at all when the chat is gone", async (w) => {
  await stored(w, chat("a", "one"));
  // A read is in flight: the rename asked for while it is waits for its turn behind it, and the
  // delete asked for next waits for the read.
  const opening = w.state.open("a");
  await drain();
  let ended = false;
  const renaming = w.state.rename("a", "New title").then(() => {
    ended = true;
  });
  const deleting = w.state.deleteChat("a");
  await drain();
  // The read ends: the delete is made, and the rename's turn comes. Nothing is written.
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, ["delete"]);
  deepStrictEqual(w.notices, []);
  strictEqual(ended, false);
  // The delete succeeds: the chat is gone, and there is nothing left to tell the page about.
  await ends(w.storage, 0, "ok");
  strictEqual(await answered(deleting), true);
  await answered(renaming);
  strictEqual(ended, true);
  deepStrictEqual(w.notices, []);
  strictEqual(w.storage.rows.get("a"), undefined);
  await answered(opening);
  deepStrictEqual(w.storage.problems, []);
});

tests("a record handed to a generation after a rename that was not written is shown under that title", async (w) => {
  await stored(w, chat("a", "one"));
  const deleting = w.state.deleteChat("a");
  await drain();
  const renaming = w.state.rename("a", "New title");
  await drain();
  await ends(w.storage, 0, "fail");
  strictEqual(await answered(deleting), false);
  await answered(renaming);
  deepStrictEqual(w.notices, ["Could not delete this chat: storage failed", RENAME_KEPT]);
  // The page hands the model a record it made before the rename was asked for.
  const stale = chat("a", "one");
  w.state.runStarted(stale);
  strictEqual(stale.title, "New title");
  const opening = w.state.open("a");
  const listing = w.state.list();
  await run(w.storage);
  const opened = await answered(opening);
  if (opened.kind !== "show") throw new Error("the chat was not shown: " + opened.kind);
  strictEqual(opened.record, stale);
  strictEqual(opened.record?.title, "New title");
  const listed = await answered(listing);
  strictEqual(listed.chats[0], stale);
  strictEqual(listed.chats[0]?.title, "New title");
  w.state.runEnded(stale);
});

tests("a later choice is not replaced by an older read", async (w) => {
  await stored(w, chat("a", "one"));
  await stored(w, chat("b", "one"));
  const first = w.state.open("a");
  await drain();
  const second = w.state.open("b");
  await drain();
  await run(w.storage);
  deepStrictEqual(await answered(first), { kind: "ignored" });
  const opened = await answered(second);
  if (opened.kind !== "show") throw new Error("the chat was not shown: " + opened.kind);
  strictEqual(opened.record?.id, "b");
  // A new chat is a choice too.
  const third = w.state.open("a");
  await drain();
  w.state.leave();
  await run(w.storage);
  deepStrictEqual(await answered(third), { kind: "ignored" });
});

tests("a chat whose deletion is waiting is not opened, before or after its read", async (w) => {
  await stored(w, chat("a", "one"));
  const opening = w.state.open("a");
  await drain();
  const deleting = w.state.deleteChat("a");
  await drain();
  // The delete is not made until the read has ended.
  await kinds(w.storage, ["get"]);
  // Asked for while the delete waits, the chat is not opened and no read is made.
  deepStrictEqual(await answered(w.state.open("a")), { kind: "ignored" });
  await kinds(w.storage, ["get"]);
  await run(w.storage);
  deepStrictEqual(await answered(opening), { kind: "ignored" });
  strictEqual(await answered(deleting), true);
  ok(!w.storage.rows.has("a"));
});

tests("a failed delete keeps what the save it skipped was carrying", async (w) => {
  const first = chat("a", "one");
  const second = chat("a", "two");
  w.state.save(first);
  await drain();
  await kinds(w.storage, ["put"]);
  w.state.save(second);
  const deleting = w.state.deleteChat("a");
  await drain();
  await run(w.storage, (op) => op.kind === "delete");
  // The first save landed; the second was not written, for the chat was being deleted.
  await kinds(w.storage, ["delete"]);
  deepStrictEqual(w.storage.rows.get("a"), first);
  strictEqual(w.state.heldRecord("a"), second);
  await ends(w.storage, 0, "fail");
  strictEqual(await answered(deleting), false);
  deepStrictEqual(w.notices, ["Could not delete this chat: storage failed"]);
  ok(!w.state.isDead("a"));
  // The newest record is what the list and a reopened chat show.
  const listing = w.state.list();
  await drain();
  await run(w.storage);
  strictEqual((await answered(listing)).chats[0], second);
  const opening = w.state.open("a");
  await drain();
  await run(w.storage);
  const opened = await answered(opening);
  if (opened.kind !== "show") throw new Error("the chat was not shown: " + opened.kind);
  strictEqual(opened.record, second);
  deepStrictEqual(w.storage.problems, []);
});

tests("a delete that succeeds leaves nothing, whatever ends afterwards", async (w) => {
  const a = chat("a", "one");
  w.state.save(a);
  await drain();
  const deleting = w.state.deleteChat("a");
  await drain();
  await run(w.storage);
  strictEqual(await answered(deleting), true);
  ok(!w.storage.rows.has("a"));
  strictEqual(w.state.heldRecord("a"), undefined);
  // A generation that ends after the chat is gone leaves nothing behind.
  w.state.runStarted(a);
  strictEqual(w.state.heldRecord("a"), undefined);
  a.messages.push(newUiMessage("assistant", "late"));
  w.state.save(a);
  w.state.runEnded(a);
  await drain();
  await kinds(w.storage, []);
  strictEqual(w.state.heldRecord("a"), undefined);
  const listing = w.state.list();
  await drain();
  await run(w.storage);
  deepStrictEqual((await answered(listing)).chats, []);
  deepStrictEqual(await answered(w.state.open("a")), { kind: "ignored" });
  deepStrictEqual(w.storage.problems, []);
});

tests("a delete that succeeds while the chat is still generating holds nothing of it, before or after the generation ends", async (w) => {
  const a = chat("a", "one");
  await stored(w, a);
  w.state.runStarted(a);
  a.messages.push(newUiMessage("assistant", "the reply so far"));
  const deleting = w.state.deleteChat("a");
  await drain();
  await run(w.storage);
  strictEqual(await answered(deleting), true);
  ok(!w.storage.rows.has("a"));
  // The generation has not ended yet: the chat is gone, and nothing of it is held.
  strictEqual(w.state.heldRecord("a"), undefined);
  const listing = w.state.list();
  await drain();
  await run(w.storage);
  deepStrictEqual((await answered(listing)).chats, []);
  // The generation ends afterwards, and its record is saved: nothing is written or held.
  w.state.save(a);
  w.state.runEnded(a);
  await drain();
  await kinds(w.storage, []);
  strictEqual(w.state.heldRecord("a"), undefined);
  ok(!w.storage.rows.has("a"));
  deepStrictEqual(await answered(w.state.open("a")), { kind: "ignored" });
  deepStrictEqual(w.storage.problems, []);
});

tests("a list read that took its copy before a delete was asked for does not bring the chat back", async (w) => {
  await stored(w, chat("a", "one"));
  const listing = w.state.list();
  await drain();
  const deleting = w.state.deleteChat("a");
  await drain();
  await run(w.storage);
  strictEqual(await answered(deleting), true);
  const listed = await answered(listing);
  strictEqual(listed.stored, true);
  deepStrictEqual(listed.chats, []);
});

tests("a list read keeps a record released while it was in flight; a failed read offers only what the page holds", async (w) => {
  const a = chat("a", "one");
  w.state.save(a);
  const listing = w.state.list();
  await drain();
  await run(w.storage);
  const listed = await answered(listing);
  strictEqual(listed.stored, true);
  strictEqual(listed.chats[0], a);
  // A read that fails says nothing about storage: a released record cannot be opened, so it
  // is not offered.
  const failing = w.state.list();
  await drain();
  await end(w.storage, "list", "fail");
  const failed = await answered(failing);
  strictEqual(failed.stored, false);
  deepStrictEqual(failed.chats, []);
  // What the page holds is offered.
  const b = chat("b", "one");
  w.state.save(b);
  const failingAgain = w.state.list();
  await drain();
  await end(w.storage, "list", "fail");
  const held = await answered(failingAgain);
  strictEqual(held.stored, false);
  strictEqual(held.chats[0], b);
  await run(w.storage);
});

tests("a generation's own record is what the list and a reopened chat show, and it is kept when the generation ends without a save", async (w) => {
  const a = chat("a", "one");
  w.state.runStarted(a);
  const listing = w.state.list();
  await drain();
  await run(w.storage);
  const listed = await answered(listing);
  strictEqual(listed.stored, true);
  strictEqual(listed.chats[0], a);
  const opening = w.state.open("a");
  await drain();
  await run(w.storage);
  const opened = await answered(opening);
  if (opened.kind !== "show") throw new Error("the chat was not shown: " + opened.kind);
  strictEqual(opened.record, a);
  // The generation ends without a save of its record: the page keeps it.
  w.state.runEnded(a);
  strictEqual(w.state.heldRecord("a"), a);
  // A later save lands and releases it.
  w.state.save(a);
  await drain();
  await run(w.storage);
  strictEqual(w.state.heldRecord("a"), undefined);
  deepStrictEqual(w.storage.rows.get("a"), a);
});

tests("a delete that fails while a chat is generating keeps the reply the generation had produced", async (w) => {
  const a = chat("a", "one");
  await stored(w, a);
  w.state.runStarted(a);
  a.messages.push(newUiMessage("assistant", "the reply so far"));
  const deleting = w.state.deleteChat("a");
  await drain();
  // The generation ends: its record is saved, and not written back.
  w.state.save(a);
  w.state.runEnded(a);
  await drain();
  await kinds(w.storage, ["delete"]);
  await ends(w.storage, 0, "fail");
  strictEqual(await answered(deleting), false);
  strictEqual(w.state.heldRecord("a"), a);
  const opening = w.state.open("a");
  await drain();
  await run(w.storage);
  const opened = await answered(opening);
  if (opened.kind !== "show") throw new Error("the chat was not shown: " + opened.kind);
  strictEqual(opened.record, a);
  ok(texts(opened.record).includes("the reply so far"));
  deepStrictEqual(w.storage.problems, []);
});

tests("a delete that fails keeps what a generation produced when it ended during the deletion without a save", async (w) => {
  const a = chat("a", "one");
  await stored(w, a);
  w.state.runStarted(a);
  a.messages.push(newUiMessage("assistant", "the reply so far"));
  const deleting = w.state.deleteChat("a");
  await drain();
  // The generation ends while the delete is waited for, and its record is not saved.
  w.state.runEnded(a);
  await drain();
  await kinds(w.storage, ["delete"]);
  await ends(w.storage, 0, "fail");
  strictEqual(await answered(deleting), false);
  ok(!w.state.isDead("a"));
  // The chat is whole again, and the reply the generation had produced is still with the page.
  strictEqual(w.state.heldRecord("a"), a);
  const opening = w.state.open("a");
  await drain();
  await run(w.storage);
  const opened = await answered(opening);
  if (opened.kind !== "show") throw new Error("the chat was not shown: " + opened.kind);
  strictEqual(opened.record, a);
  ok(texts(opened.record).includes("the reply so far"));
  // A save of it now writes what storage was missing.
  w.state.save(a);
  await drain();
  await run(w.storage);
  ok(texts(w.storage.rows.get("a")).includes("the reply so far"));
  strictEqual(w.state.heldRecord("a"), undefined);
  deepStrictEqual(w.storage.problems, []);
});

tests("a generation that ends without a save keeps what it produced when an older save lands", async (w) => {
  const a = chat("a", "one");
  await stored(w, a);
  w.state.runStarted(a);
  a.messages.push(newUiMessage("assistant", "so far"));
  // A save asked for while the generation runs: storage is given it now, and holds it.
  w.state.save(a);
  await drain();
  await kinds(w.storage, ["put"]);
  a.messages.push(newUiMessage("assistant", "the rest"));
  // The generation ends without a save of its own.
  w.state.runEnded(a);
  strictEqual(w.state.heldRecord("a"), a);
  await ends(w.storage, 0, "ok");
  await drain();
  // The older save wrote what the record was when storage was given it, which is not what the
  // record holds now: the record is still the page's.
  ok(!texts(w.storage.rows.get("a")).includes("the rest"));
  strictEqual(w.state.heldRecord("a"), a);
  const opening = w.state.open("a");
  await drain();
  await run(w.storage);
  const opened = await answered(opening);
  if (opened.kind !== "show") throw new Error("the chat was not shown: " + opened.kind);
  strictEqual(opened.record, a);
  ok(texts(opened.record).includes("the rest"));
  // A save asked for after the end writes what the record holds, and releases it.
  w.state.save(a);
  await drain();
  await run(w.storage);
  ok(texts(w.storage.rows.get("a")).includes("the rest"));
  strictEqual(w.state.heldRecord("a"), undefined);
  deepStrictEqual(w.storage.problems, []);
});

tests("a save asked for before a generation ends, that storage has not been given yet, writes the record as the generation leaves it", async (w) => {
  const a = chat("a", "one");
  await stored(w, a);
  // A read is in flight: the save asked for while it is takes its turn after it.
  const opening = w.state.open("a");
  await drain();
  await kinds(w.storage, ["get"]);
  w.state.runStarted(a);
  a.messages.push(newUiMessage("assistant", "the reply"));
  w.state.save(a);
  await drain();
  await kinds(w.storage, ["get"]);
  // The generation ends without a save of its own: the save waiting for its turn will write
  // the record as it is now.
  w.state.runEnded(a);
  strictEqual(w.state.heldRecord("a"), a);
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, ["put"]);
  await ends(w.storage, 0, "ok");
  await drain();
  ok(texts(w.storage.rows.get("a")).includes("the reply"));
  strictEqual(w.state.heldRecord("a"), undefined);
  // The open's read came back while the record was still the page's: that is what it showed.
  const opened = await answered(opening);
  if (opened.kind !== "show") throw new Error("the chat was not shown: " + opened.kind);
  strictEqual(opened.record, a);
  deepStrictEqual(w.storage.problems, []);
});

tests("a save of another record of the chat, that storage has not been given yet, does not stand for the record a generation leaves", async (w) => {
  const a = chat("a", "one");
  await stored(w, a);
  // A read is in flight, and a save of the record the page has is waiting for its turn behind
  // it: storage has not been given that save yet.
  const opening = w.state.open("a");
  await drain();
  w.state.save(a);
  await drain();
  await kinds(w.storage, ["get"]);
  // A generation of another record of the same chat — as a page that rebuilt the chat's record
  // would give — starts and ends without a save of its own.
  const b = clone(a);
  w.state.runStarted(b);
  b.messages.push(newUiMessage("assistant", "the reply"));
  w.state.runEnded(b);
  // The page holds the record the generation left, not the one the waiting save will write.
  strictEqual(w.state.heldRecord("a"), b);
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, ["put"]);
  await ends(w.storage, 0, "ok");
  await drain();
  ok(!texts(w.storage.rows.get("a")).includes("the reply"));
  strictEqual(w.state.heldRecord("a"), b);
  // A save of the generation's record asked for after the end writes it, and releases it.
  w.state.save(b);
  await drain();
  await run(w.storage);
  ok(texts(w.storage.rows.get("a")).includes("the reply"));
  strictEqual(w.state.heldRecord("a"), undefined);
  await answered(opening);
  deepStrictEqual(w.storage.problems, []);
});

tests("a delete that fails keeps the record a generation of another record of the chat left, though a save of the first is waiting", async (w) => {
  const a = chat("a", "one");
  await stored(w, a);
  const opening = w.state.open("a");
  await drain();
  w.state.save(a);
  await drain();
  const b = clone(a);
  w.state.runStarted(b);
  b.messages.push(newUiMessage("assistant", "the reply"));
  const deleting = w.state.deleteChat("a");
  await drain();
  // The generation ends while the delete is waited for, without a save of its own.
  w.state.runEnded(b);
  strictEqual(w.state.heldRecord("a"), b);
  await ends(w.storage, 0, "ok");
  await drain();
  // The waiting save takes its turn while the chat is being deleted: it is not written.
  await kinds(w.storage, ["delete"]);
  await ends(w.storage, 0, "fail");
  strictEqual(await answered(deleting), false);
  // The chat is whole again, and the reply the generation had produced is still with the page.
  strictEqual(w.state.heldRecord("a"), b);
  const reopening = w.state.open("a");
  await drain();
  await run(w.storage);
  const opened = await answered(reopening);
  if (opened.kind !== "show") throw new Error("the chat was not shown: " + opened.kind);
  strictEqual(opened.record, b);
  ok(texts(opened.record).includes("the reply"));
  await answered(opening);
  deepStrictEqual(w.storage.problems, []);
});

tests("a chat whose deletion is waiting, or done, takes no new generation", async (w) => {
  const a = chat("a", "one");
  await stored(w, a);
  const deleting = w.state.deleteChat("a");
  await drain();
  // While the delete is waited for.
  w.state.runStarted(a);
  strictEqual(w.state.heldRecord("a"), undefined);
  const opening = w.state.open("a");
  await drain();
  deepStrictEqual(await answered(opening), { kind: "ignored" });
  await ends(w.storage, 0, "fail");
  strictEqual(await answered(deleting), false);
  // The delete failed: the chat is whole, and a generation of it is held as any other.
  w.state.runStarted(a);
  strictEqual(w.state.heldRecord("a"), a);
  w.state.runEnded(a);
  strictEqual(w.state.heldRecord("a"), a);
  w.state.save(a);
  await drain();
  await run(w.storage);
  strictEqual(w.state.heldRecord("a"), undefined);
  // After a delete that succeeded.
  const again = w.state.deleteChat("a");
  await drain();
  await run(w.storage);
  strictEqual(await answered(again), true);
  w.state.runStarted(a);
  strictEqual(w.state.heldRecord("a"), undefined);
  w.state.runEnded(a);
  strictEqual(w.state.heldRecord("a"), undefined);
  const listing = w.state.list();
  await drain();
  await run(w.storage);
  deepStrictEqual((await answered(listing)).chats, []);
  deepStrictEqual(await answered(w.state.open("a")), { kind: "ignored" });
  deepStrictEqual(w.storage.problems, []);
});

tests("a rename takes its turn among the chat's saves, and a chat that is being deleted is not renamed", async (w) => {
  const a = chat("a", "one");
  w.state.save(a);
  const renaming = w.state.rename("a", "New title");
  await drain();
  await kinds(w.storage, ["put"]);
  await run(w.storage);
  await answered(renaming);
  strictEqual(w.storage.rows.get("a")!.title, "New title");
  strictEqual(a.title, "New title");
  deepStrictEqual(texts(w.storage.rows.get("a")), ["one"]);
  // A chat that is not stored is left alone; its next save carries the title.
  const b = chat("b", "one");
  const renamingB = w.state.rename("b", "Only here");
  await drain();
  await run(w.storage);
  await answered(renamingB);
  ok(!w.storage.rows.has("b"));
  w.state.save(b);
  await drain();
  await run(w.storage);
  strictEqual(w.storage.rows.get("b")!.title, "Only here");
  // A rename asked for before the delete has ended when the delete is made.
  const d = chat("d", "one");
  await stored(w, d);
  const renamingD = w.state.rename("d", "Before");
  await drain();
  const deletingD = w.state.deleteChat("d");
  await drain();
  await kinds(w.storage, ["update"]);
  await run(w.storage);
  await answered(renamingD);
  strictEqual(await answered(deletingD), true);
  ok(!w.storage.rows.has("d"));
  // A rename asked for while the delete waits is not made.
  const c = chat("c", "one");
  await stored(w, c);
  const deleting = w.state.deleteChat("c");
  await drain();
  const late = w.state.rename("c", "Too late");
  await drain();
  await kinds(w.storage, ["delete"]);
  await run(w.storage);
  await answered(late);
  strictEqual(await answered(deleting), true);
  ok(!w.storage.rows.has("c"));
  deepStrictEqual(w.storage.problems, []);
});

tests("a generation of the record a waiting save was started for takes the place of the record an earlier generation left", async (w) => {
  const b = chat("a", "one");
  await stored(w, b);
  // A read is in flight, and a save of the record the page has is waiting for its turn behind
  // it: storage has not been given that save yet.
  const opening = w.state.open("a");
  await drain();
  w.state.save(b);
  await drain();
  await kinds(w.storage, ["get"]);
  // A generation of another record of the same chat ends without a save of its own: the page
  // holds what it left.
  const c = clone(b);
  w.state.runStarted(c);
  c.messages.push(newUiMessage("assistant", "from the first generation"));
  w.state.runEnded(c);
  strictEqual(w.state.heldRecord("a"), c);
  // A generation of the record the waiting save was started for ends before that save has
  // reached storage: what it leaves is the newest record the page has, and it is what is held.
  w.state.runStarted(b);
  b.messages.push(newUiMessage("assistant", "from the second generation"));
  w.state.runEnded(b);
  strictEqual(w.state.heldRecord("a"), b);
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, ["put"]);
  await ends(w.storage, 0, "ok");
  await drain();
  // The waiting save wrote the record as the second generation left it, and nothing is held.
  ok(texts(w.storage.rows.get("a")).includes("from the second generation"));
  strictEqual(w.state.heldRecord("a"), undefined);
  await answered(opening);
  deepStrictEqual(w.storage.problems, []);
});

tests("a rename that a delete cancelled leaves its title with the page: the list and an opened chat show it, and a later save puts it", async (w) => {
  const a = chat("a", "one");
  await stored(w, a);
  // A read is in flight: the rename asked for while it is waits for its turn behind it.
  const opening = w.state.open("a");
  await drain();
  const renaming = w.state.rename("a", "New title");
  await drain();
  await kinds(w.storage, ["get"]);
  // The delete is asked for before storage has been given the rename: the rename is not
  // written, and the delete waits for the read.
  const deleting = w.state.deleteChat("a");
  await drain();
  await kinds(w.storage, ["get"]);
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, ["delete"]);
  await ends(w.storage, 0, "fail");
  await answered(renaming);
  strictEqual(await answered(deleting), false);
  ok(!w.state.isDead("a"));
  strictEqual(w.storage.rows.get("a")!.title, "chat a");
  // The rename was not written, and the page is told so once the delete has ended.
  deepStrictEqual(w.notices, ["Could not delete this chat: storage failed", RENAME_KEPT]);
  // The chat is whole again, and its title is not in storage: the page is shown the title it
  // gave, in the list and when the chat is opened.
  const listing = w.state.list();
  await drain();
  await run(w.storage);
  const listed = await answered(listing);
  strictEqual(listed.stored, true);
  strictEqual(listed.chats[0]!.title, "New title");
  const reopening = w.state.open("a");
  await drain();
  await run(w.storage);
  const opened = await answered(reopening);
  if (opened.kind !== "show") throw new Error("the chat was not shown: " + opened.kind);
  strictEqual(opened.record?.title, "New title");
  deepStrictEqual(texts(opened.record), ["one"]);
  // A save of the chat puts the title.
  w.state.save(a);
  await drain();
  await run(w.storage);
  strictEqual(w.storage.rows.get("a")!.title, "New title");
  await answered(opening);
  deepStrictEqual(w.storage.problems, []);
});

/** A small generator with a seed, so that a sequence that fails can be run again. */
function generator(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const IDS = ["a", "b", "c"];

/** What every turn of a chat has, whatever it is a turn of. */
interface TurnFields {
  /** The turn asked for just before this one on the chat, if any. */
  after: Turn | null;
  /** This was asked for before the chat's delete was asked for: the delete waits for this
   *  turn, and it has ended before the delete is made. */
  earlier: boolean;
  /** The turn has come. */
  started: boolean;
  /** A save or a rename that was asked for while the chat was being deleted or gone, or that
   *  storage had not been given when a delete was asked for, is not written. */
  skipped: boolean;
  /** The operation storage was given for this turn, if it is written. */
  op: Op | null;
  /** The turn has ended: storage has answered its operation, or it was not written. */
  ended: boolean;
}

/** The turn of an open: it reads once, whatever the chat is. */
interface Read extends TurnFields {
  kind: "read";
}

/** One save the scenario asked for, and the operation storage was given for it. */
interface Ticket extends TurnFields {
  kind: "save";
  landed: boolean;
  /** The save's own promise has ended. */
  done: boolean;
  /** When it was asked for. */
  turn: number;
  /** The record the page handed the model for this save. */
  obj: ChatRecord;
}

/** One put storage was asked for: the save it writes, what it must write, and when it ended. */
interface Write {
  ticket: Ticket;
  expected: ChatRecord;
  /** Which write of the chat this is, counted from the first. */
  number: number;
  endedAt: number;
}

/** One rename the scenario asked for, and when storage wrote it. */
interface Rename extends TurnFields {
  kind: "rename";
  title: string;
  /** A later rename has replaced this one's title before its turn came: it is not written. */
  replaced: boolean;
  landed: boolean;
  /** The rename's own promise has ended. */
  done: boolean;
  endedAt: number;
}

/** One thing the scenario asked of a chat: a read, a save or a rename. The turns come in the
 *  order they were asked for: the turn of each comes when the turn of the one asked for just
 *  before it has ended, and ends when storage has answered the operation it was given — or at
 *  once, when it is a save or a rename that is not written: one asked for while the chat was
 *  being deleted or gone, or one that storage had not been given when a delete was asked for.
 *  So the operation storage is given for a chat belongs to one turn: the one that has come and
 *  that has not been given one. */
type Turn = Read | Ticket | Rename;

/**
 * One seeded run: a few chats, each with one record that the page changes in place — and
 * snapshots of it that it hands the model when a save of the chat is still waiting, so that
 * every write can be told from the others — driven through saves, generations, opens, list
 * reads, deletes and renames while
 * storage operations are held, answered late and made to fail. What is checked after every
 * step, and when everything has ended, is what the page may show and what storage may hold.
 *
 * What the page must hold ahead of storage, and which chats are being deleted, is worked out
 * here from what the scenario asked for and from what storage was asked to do and answered —
 * not from the model's own account of it. A model that lost a record, or did not write one,
 * cannot make its own expectation stale.
 */
class Scenario {
  readonly storage = new FakeStorage();
  readonly notices: string[] = [];
  /** What the page must have been told, in the order it must have been told it. */
  private readonly expectedNotices: string[] = [];
  readonly state: ChatState;
  readonly records = new Map<string, ChatRecord>();
  /** The run's own copy of every chat's record: the same changes the page makes to its
   *  record, made here, so that what a write must hold does not come from the object the
   *  model was given. */
  private readonly shadow = new Map<string, ChatRecord>();
  readonly deleted = new Set<string>();
  readonly running = new Set<string>();
  /** The chats whose delete has been asked for and whose delete in storage has not ended. */
  readonly deleting = new Set<string>();
  /** The renames of a chat that its delete cancelled and whose turn has come: the page is told
   *  of them once that delete has ended, as long as the chat is still there. */
  private readonly kept = new Map<string, Rename[]>();
  readonly titles = new Map<string, string>();
  /** What was done, in order, for the report of a sequence that fails. */
  readonly trace: string[] = [];
  /** How many of the things that were started have not answered yet. */
  private pending = 0;
  /** What went wrong in something the scenario started, raised in the step it went wrong in. */
  private failure: Error | null = null;
  /** Every save asked for a chat, in the order they were asked. */
  private readonly tickets = new Map<string, Ticket[]>();
  /** The newest record the page handed the model for a chat — a save's, or the record a
   *  generation left — and how many writes of the chat storage had been given by then: the page
   *  holds that record until a write of that very record, given to storage after it was handed
   *  over, has landed. */
  private readonly handed = new Map<string, { obj: ChatRecord; after: number }>();
  /** How many writes of a chat storage has been given. */
  private readonly puts = new Map<string, number>();
  /** The run's own copy of every snapshot of a record the page handed the model. */
  private readonly snapshots = new WeakMap<ChatRecord, ChatRecord>();
  /** Every put storage was asked for, by chat, in the order they were asked for. */
  private readonly writes = new Map<string, Write[]>();
  private readonly written = new WeakMap<Op, Write>();
  /** Every rename asked for, by chat, in the order they were asked for. */
  private readonly renames = new Map<string, Rename[]>();
  private readonly writtenRename = new WeakMap<Op, Rename>();
  /** Every read, save and rename asked of a chat, in the order they were asked for: their
   *  turns come in that order. */
  private readonly turns = new Map<string, Turn[]>();
  /** How many operations have ended, to tell what ended after what. */
  private ended = 0;
  private readonly deleteOutcome = new Map<string, boolean>();
  private choices = 0;
  private turn = 0;
  /** How many list requests have been asked of the scenario, and which of them storage must
   *  fail: one in five, by the request's own number, whatever pace and order answers come in. */
  private listCalls = 0;
  private readonly listFailure = new Map<number, boolean>();
  /** For each list read still waiting, the records the page held while it waited. */
  private readonly listHeld = new Map<number, Map<string, ChatRecord>>();
  /** The list reads an answer has been given for. */
  private readonly listTaken = new WeakSet<Op>();
  /** What the sequence went through, to tell that the seeded runs are not empty of it. */
  readonly tally = { shown: 0, ignored: 0, unreadable: 0, lists: 0, unreadableLists: 0, listFailuresPlanned: 0, endedUnsaved: 0 };

  constructor(
    private readonly random: () => number,
    make: (storage: FakeStorage, notify: (text: string) => void) => ChatState = (storage, notify) => new ChatState(storage, notify)
  ) {
    reset();
    this.state = watch(make(this.storage, (text) => {
      this.notices.push(text);
    }));
    this.storage.isDead = (id) => this.dead(id);
    this.storage.onMade = (op) => {
      if (op.kind === "list") {
        if (op.listCall === undefined) this.storage.problems.push("a list read was made outside a list request: " + op.seq);
        return;
      }
      if (op.id === null) return;
      if (op.kind === "delete") {
        // The delete waits for every turn of the chat that was asked for before it: each of
        // them has ended by now, and each save and rename among them that was not skipped
        // has been given to storage.
        for (const turn of this.turns.get(op.id) ?? []) {
          if (!turn.earlier) continue;
          if (!turn.ended) this.storage.problems.push("a delete was made before a " + turn.kind + " asked for before it had ended: " + op.id);
          if (turn.kind !== "read" && !turn.skipped && !(turn.kind === "rename" && turn.replaced) && turn.op === null) this.storage.problems.push("a delete was made before a " + turn.kind + " asked for before it was given to storage: " + op.id);
        }
        // One deletion of a chat is under way at a time: a second request for it is that same
        // deletion, and storage is not given a second operation.
        if (!this.deleting.has(op.id)) this.storage.problems.push("storage was given a delete for a chat that was not being deleted: " + op.id);
        if (this.storage.open.some((other) => other !== op && other.kind === "delete" && other.id === op.id)) this.storage.problems.push("storage was given a second delete for a chat whose deletion was under way: " + op.id);
        return;
      }
      // Storage is given one operation at a time for a chat, and for the turn that is waiting
      // for it: the first turn that has come, that has not ended, that was not skipped, and
      // that storage has not been given an operation for. So each put is the write of one
      // save, and of the save whose turn has come. A save or a rename whose own promise has
      // answered without an operation of its own is not waiting for anything: its turn ended
      // without being given to storage, and the operation is for the turn after it.
      const turns = this.turns.get(op.id) ?? [];
      const waiting = (candidate: Turn): boolean => candidate.started && !candidate.ended && !candidate.skipped && candidate.op === null;
      let turn = turns.find(waiting);
      while (turn !== undefined && turn.kind !== "read" && turn.done) {
        turn.ended = true;
        this.storage.problems.push("a " + turn.kind + " ended without being given to storage: " + op.id);
        this.advance(op.id);
        turn = turns.find(waiting);
      }
      if (turn === undefined) {
        this.storage.problems.push("storage was given an operation that no turn was waiting for: " + op.kind + " " + op.id);
        return;
      }
      // An operation is given for the turn of its own kind, and for the save, of the turn that
      // has come, the very record the page handed the model for it: no other save's record may
      // be written in its place, whatever it holds. That is what tells the put of a later save
      // from the put of an earlier one whose turn made none.
      const wants = op.kind === "put" ? "save" : op.kind === "update" ? "rename" : "read";
      if (turn.kind !== wants) {
        this.storage.problems.push("a " + (op.kind === "get" ? "read" : op.kind) + " was made for the turn of a " + turn.kind + ": " + op.id);
        return;
      }
      turn.op = op;
      if (op.kind === "put") {
        const ticket = turn as Ticket;
        // What a put must write: the record of the save whose turn has come, as the page made
        // it, under the latest title the page has given the chat by now — whatever title that
        // record was handed over with, and whether or not the model has shown it since.
        const expected = this.titled(this.contentOf(ticket.obj, op.id), op.id)!;
        if (op.record !== ticket.obj) {
          this.storage.problems.push("a put was given a record that is not the one of the save whose turn had come: " + op.id);
          return;
        }
        const number = (this.puts.get(op.id) ?? 0) + 1;
        this.puts.set(op.id, number);
        const write: Write = { ticket, expected: clone(expected), number, endedAt: 0 };
        this.written.set(op, write);
        const writes = this.writes.get(op.id);
        if (writes === undefined) this.writes.set(op.id, [write]);
        else writes.push(write);
        return;
      }
      if (op.kind === "update") this.writtenRename.set(op, turn as Rename);
    };
    this.storage.onEnded = (op, entry) => {
      const turn = op.id === null ? undefined : (this.turns.get(op.id) ?? []).find((candidate) => candidate.op === op);
      if (entry.result === "failed") {
        // Every operation that fails is told to the page, and the page is told in the order
        // they failed: this before what the turn that was waiting for it tells it.
        if (entry.kind === "put") this.expectedNotices.push("Could not save this chat: storage failed");
        else if (entry.kind === "delete") this.expectedNotices.push("Could not delete this chat: storage failed");
        else if (entry.kind === "update") this.expectedNotices.push("Could not rename this chat: storage failed");
      }
      if (entry.kind === "update" && turn !== undefined) {
        // The update asked for the title of the rename whose turn had come, whether storage
        // wrote it, found no row, or failed: the recorded change is asked what title it would
        // write, so an update carrying an earlier rename's title cannot be taken for another's.
        const rename = this.writtenRename.get(op);
        if (rename !== undefined) {
          const row = entry.result !== "failed" ? (entry.result as ChatRecord | undefined) : undefined;
          if (row !== undefined) {
            if (row.title !== rename.title) this.storage.problems.push("an update wrote another title than the one of the rename whose turn had come: " + entry.id);
            rename.landed = true;
          } else if (op.change === undefined) {
            this.storage.problems.push("an update carried no change whose title could be told: " + entry.id);
          } else {
            try {
              const asked = op.change(clone(chat(entry.id as string, "probe")));
              if (asked.title !== rename.title) this.storage.problems.push("an update asked storage for another title than the one of the rename whose turn had come: " + entry.id);
            } catch {
              this.storage.problems.push("an update failed when asked what title it would write: " + entry.id);
            }
          }
          if (entry.result !== "failed") rename.endedAt = ++this.ended;
        }
      }
      if (entry.result !== "failed" && entry.kind === "update" && turn !== undefined && entry.result === undefined) {
        // Storage has no copy of the chat: the title was not written, and the page is told so
        // before anything the turn that was waiting for this one says.
        this.expectedNotices.push(RENAME_MISSING);
      }
      // The turn this operation was given for has ended, and the turn that was waiting for it
      // comes now.
      if (turn !== undefined) {
        turn.ended = true;
        this.advance(op.id as string);
      }
      if (entry.result === "failed") {
        if (entry.kind !== "delete" || entry.id === null) return;
        // A delete that failed leaves the chat whole.
        this.deleting.delete(entry.id);
        this.deleteOutcome.set(entry.id, false);
        // The renames that this delete cancelled tell the page now that it has ended, as long
        // as the chat is still there.
        const kept = this.kept.get(entry.id) ?? [];
        this.kept.delete(entry.id);
        for (let index = 0; index < kept.length; index += 1) this.expectedNotices.push(RENAME_KEPT);
        return;
      }
      if (entry.kind === "put") {
        const write = this.written.get(op);
        if (write === undefined) return;
        // What storage was asked to write, and has written, is what the run expected of it.
        deepStrictEqual(entry.result, write.expected, "a put wrote something else than the record of the save it was given for, as it was when storage was asked to write it: " + entry.id);
        write.ticket.landed = true;
        write.endedAt = ++this.ended;
        // A write of the record the page handed over last, given to storage after it was handed
        // over, has landed, and no other save of that record is still to come: the page holds
        // that record no longer.
        const handed = this.handed.get(entry.id as string);
        const toCome = (this.tickets.get(entry.id as string) ?? []).some((ticket) => ticket !== write.ticket && ticket.obj === write.ticket.obj && !ticket.ended && !ticket.skipped);
        if (handed !== undefined && handed.obj === write.ticket.obj && write.number > handed.after && !toCome) this.handed.delete(entry.id as string);
        return;
      }
      if (entry.kind !== "delete" || entry.id === null) return;
      // A delete that ended has removed the chat.
      this.deleting.delete(entry.id);
      this.deleteOutcome.set(entry.id, true);
      this.deleted.add(entry.id);
      // The chat is gone: there is nothing left to tell the page of the renames it cancelled.
      this.kept.delete(entry.id);
    };
    for (const id of IDS) {
      const record = chat(id, "start");
      this.records.set(id, record);
      this.shadow.set(id, clone(record));
    }
  }

  /** One step: start something, or end one storage operation. */
  async step(): Promise<void> {
    const roll = this.random();
    const id = IDS[Math.floor(this.random() * IDS.length)] as string;
    if (this.storage.open.length > 8) this.release();
    else if (roll < 0.27) this.save(id);
    else if (roll < 0.35) this.startRun(id);
    else if (roll < 0.43) this.endRun(id);
    else if (roll < 0.57) this.open(id);
    else if (roll < 0.61) this.leave();
    else if (roll < 0.72) this.list();
    // Deletes are rare, so that most chats are still there to be saved, read and renamed.
    else if (roll < 0.74) this.remove(id);
    else if (roll < 0.84) this.rename(id);
    else this.release();
    await this.quiesce();
    if (this.failure !== null) throw this.failure;
    this.check();
    this.trace.push(
      `   ended [${this.storage.log
        .slice(-6)
        .map((entry) => entry.kind + " " + (entry.id ?? "-") + (entry.result === "failed" ? " failed" : ""))
        .join(", ")}], in flight [${this.storage.open.map((op) => op.kind + " " + (op.id ?? "-")).join(", ")}]`
    );
  }

  /** Ends every storage operation with success, and waits for everything that was started. */
  async settle(): Promise<void> {
    await this.drive();
    this.check();
    for (const id of IDS) {
      if (this.deleted.has(id)) continue;
      // What a reopened chat shows is the newest record: the one the page holds, or storage's.
      const turn = this.askedRead(id);
      let opened: Opened | undefined;
      this.started(this.state.open(id).then((answer) => { opened = answer; }));
      await this.drive();
      if (opened === undefined) throw new Error("the last open of " + id + " did not answer");
      if (opened.kind !== "show") throw new Error("a chat that was not deleted cannot be opened: " + id);
      const read = this.storage.log.find((entry) => entry.op === turn.op);
      if (read === undefined || read.result === "failed") throw new Error("the last open of " + id + " read nothing");
      const held = this.heldObj(id);
      if (held !== undefined) strictEqual(opened.record, held);
      else deepStrictEqual(opened.record, this.titled((read.result as ChatRecord | undefined) ?? null, id));
    }
    // What the final opens did, or anything a task they scheduled did, is checked like every
    // other operation: a faulty model cannot leave a problem that settlement ignores.
    this.check();
    const unused = this.storage.log.filter((entry) => entry.kind === "list" && !this.listTaken.has(entry.op));
    if (unused.length > 0) throw new Error("a list read was given without a list request to answer: " + unused.length);
  }

  /** Something the scenario started and that is checked when it answers. */
  private started(promise: Promise<unknown>): void {
    this.pending += 1;
    promise
      .catch((err: unknown) => {
        if (this.failure === null) this.failure = err as Error;
      })
      .finally(() => {
        this.pending -= 1;
      });
  }

  /** A turn that has come, that was not skipped, and that storage has not been given an
   *  operation for yet. */
  private owed(): { id: string; turn: Turn } | undefined {
    for (const [id, turns] of this.turns) {
      const turn = turns.find((candidate) => candidate.started && !candidate.ended && !candidate.skipped && candidate.op === null);
      if (turn !== undefined) return { id, turn };
    }
    return undefined;
  }

  /** Lets what is pending run, and waits for a turn that has come to be given to storage,
   *  running every task the model has scheduled however far ahead, until no turn is owed and
   *  no scheduled task is left. A turn whose operation never comes, with no task or call left
   *  to make it, is told so. */
  private async quiesce(): Promise<void> {
    for (;;) {
      const before = seen;
      await flush();
      if (runNextTask()) {
        await flush();
        continue;
      }
      const owed = this.owed();
      if (seen !== before) continue;
      if (owed === undefined) return;
      throw new Error("storage was not given the operation of a " + owed.turn.kind + " whose turn had come: " + owed.id);
    }
  }

  /** Drives everything that was started to its end: storage is answered as its operations are
   *  made, and every task the model scheduled is run, with no wall-clock bound. A model that
   *  leaves something unanswered, with no operation open and no task left, is told so. */
  private async drive(): Promise<void> {
    for (;;) {
      if (this.failure !== null) throw this.failure;
      const owed = this.owed();
      if (this.pending === 0 && this.storage.open.length === 0 && owed === undefined && !hasVirtualTasks()) return;
      const before = seen;
      await run(
        this.storage,
        undefined,
        (op) => (op.kind === "list" && this.listFailure.get(op.listCall ?? -1) === true ? "fail" : "ok"),
        flush,
        false
      );
      await flush();
      if (this.failure !== null) throw this.failure;
      if (seen !== before) continue;
      if (runNextTask()) {
        await flush();
        continue;
      }
      const nowOwed = this.owed();
      if (this.pending === 0 && this.storage.open.length === 0 && nowOwed === undefined && !hasVirtualTasks()) return;
      throw new Error(
        "the model left something unanswered" +
          (nowOwed === undefined ? "" : ": the operation of a " + nowOwed.turn.kind + " whose turn had come, for " + nowOwed.id)
      );
    }
  }

  /** A chat that is being deleted, or is gone, takes no new turn and is not written back. */
  private dead(id: string): boolean {
    return this.deleting.has(id) || this.deleted.has(id);
  }

  /** Whether the page must hold a record of the chat ahead of storage: the record of a
   *  generation that is running, or the newest record it handed over, which storage has not
   *  been given since. A save that was asked for while the chat was being deleted is never
   *  written, so its record stays held. */
  private holds(id: string): boolean {
    if (this.deleted.has(id)) return false;
    return this.running.has(id) || this.handed.has(id);
  }

  /** The record the page holds ahead of storage for a chat. */
  private heldObj(id: string): ChatRecord | undefined {
    if (this.deleted.has(id)) return undefined;
    if (this.running.has(id)) return this.records.get(id);
    return this.handed.get(id)?.obj;
  }

  /** What the run's own copy says a record the page handed the model holds: the page's record
   *  as the page has changed it, or a snapshot as it was taken. The title is not in it: what a
   *  record must be shown and written under is `titled` of this. */
  private contentOf(obj: ChatRecord, id: string): ChatRecord {
    return obj === this.records.get(id) ? this.shadow.get(id)! : this.snapshots.get(obj)!;
  }

  /** The stored record as the page is shown it: under the latest title a rename gave the chat,
   *  whether or not that rename was written. */
  private titled(record: ChatRecord | null, id: string): ChatRecord | null {
    if (record === null) return null;
    const title = this.titles.get(id);
    return title === undefined ? record : { ...record, title };
  }

  /** A turn is asked of a chat: it comes after the turns asked of it before. */
  private enqueue(id: string, turn: Turn): void {
    const turns = this.turns.get(id);
    if (turns === undefined) this.turns.set(id, [turn]);
    else turns.push(turn);
    this.advance(id);
  }

  /** The turns of a chat come in the order they were asked for: the turn of each comes when
   *  the turn of the one asked for just before it has ended. A turn that is not written is over
   *  at once; a read is always made. */
  private advance(id: string): void {
    const turns = this.turns.get(id);
    if (turns === undefined) return;
    for (const turn of turns) {
      if (turn.started) continue;
      if (turn.after !== null && !turn.after.ended) return;
      turn.started = true;
      // A rename that a later rename replaced before its turn came is not written either: that
      // is told when the later one is asked for.
      const replaced = turn.kind === "rename" && (turn as Rename).replaced;
      if (!turn.skipped && !replaced) return;
      turn.ended = true;
      // A rename that is not written because the chat is being deleted tells the page so once
      // that delete has ended, as long as the chat is still there.
      if (turn.kind === "rename" && turn.skipped) {
        if (!this.deleting.has(id)) {
          if (!this.deleted.has(id)) this.expectedNotices.push(RENAME_KEPT);
        } else {
          const kept = this.kept.get(id);
          if (kept === undefined) this.kept.set(id, [turn as Rename]);
          else kept.push(turn as Rename);
        }
      }
    }
  }

  /** The turn that was asked for last of a chat, if any. */
  private last(id: string): Turn | null {
    return this.turns.get(id)?.at(-1) ?? null;
  }

  /** A save is asked for a chat, for the record the page hands the model. */
  private asked(id: string, obj: ChatRecord): Ticket {
    const ticket: Ticket = {
      kind: "save",
      after: this.last(id),
      earlier: !this.dead(id),
      started: false,
      // A save asked for while the chat is being deleted, or after it is gone, is not written.
      skipped: this.dead(id),
      op: null,
      ended: false,
      landed: false,
      done: false,
      turn: this.turn,
      obj,
    };
    this.enqueue(id, ticket);
    const tickets = this.tickets.get(id);
    if (tickets === undefined) this.tickets.set(id, [ticket]);
    else tickets.push(ticket);
    return ticket;
  }

  /** An open is asked for a chat: it reads once, in the chat's turn among its reads, saves
   *  and renames. */
  private askedRead(id: string): Read {
    const read: Read = { kind: "read", after: this.last(id), earlier: !this.dead(id), started: false, skipped: false, op: null, ended: false };
    this.enqueue(id, read);
    return read;
  }

  /** Keeps every record the page holds now with each list read still waiting. */
  private recordHeldForLists(): void {
    if (this.listHeld.size === 0) return;
    for (const seen of this.listHeld.values()) {
      for (const id of IDS) {
        const held = this.heldObj(id);
        if (held !== undefined) seen.set(id, held);
      }
    }
  }

  private save(id: string): void {
    // A chat that is being deleted takes no new turn; only the generation it had can end.
    if (this.deleted.has(id) || (this.dead(id) && !this.running.has(id))) return;
    const record = this.records.get(id)!;
    this.turn += 1;
    // The same message goes into the page's record and into the run's own copy of it.
    const message = newUiMessage("user", "turn " + this.turn);
    record.messages.push(message);
    record.updatedAt = this.turn;
    const shadow = this.shadow.get(id)!;
    shadow.messages.push(clone(message));
    shadow.updatedAt = this.turn;
    // A save carries the newest title asked for by the time it is asked.
    shadow.title = this.titles.get(id) ?? shadow.title;
    const ticket = this.asked(id, this.hand(id, record));
    this.trace.push("save " + id);
    this.started(this.state.save(ticket.obj).then(() => {
      ticket.done = true;
      // The save has ended: storage has answered a write of its own, or it was not written.
      if (!ticket.skipped) ok(ticket.op !== null && ticket.ended, "a save ended without storage having answered a write of its own: " + id);
    }));
    this.recordHeldForLists();
  }

  /** The record the page hands the model for a save: its own, as it does — or, when a save of
   *  the chat is still to come, a snapshot of the record as it is now, so that the write of
   *  each save can be told from the others: with one object for two saves, a put made for the
   *  later save could not be told from the put of the earlier one. The newest record handed
   *  over is what the page holds ahead of storage. */
  private hand(id: string, record: ChatRecord): ChatRecord {
    const waiting = (this.tickets.get(id) ?? []).some((ticket) => !ticket.ended);
    let given = record;
    if (waiting) {
      given = clone(record);
      this.snapshots.set(given, clone(this.shadow.get(id)!));
    }
    this.handed.set(id, { obj: given, after: this.puts.get(id) ?? 0 });
    return given;
  }

  private startRun(id: string): void {
    if (this.deleted.has(id) || this.running.has(id) || this.dead(id)) return;
    this.running.add(id);
    this.trace.push("generation starts for " + id);
    this.state.runStarted(this.records.get(id)!);
    this.recordHeldForLists();
  }

  private endRun(id: string): void {
    if (!this.running.delete(id)) return;
    const record = this.records.get(id)!;
    this.turn += 1;
    record.updatedAt = this.turn;
    const shadow = this.shadow.get(id)!;
    shadow.updatedAt = this.turn;
    shadow.title = this.titles.get(id) ?? shadow.title;
    this.trace.push("generation ends for " + id);
    // What the generation leaves is the newest record the page has, and storage has not been
    // given it: the page holds it until a write of it, given to storage after this, has landed.
    // Three times in ten the generation ends without a save of its record, as one that is
    // stopped or fails does.
    const endsWith = (): void => {
      this.state.runEnded(record);
      if (!this.deleted.has(id)) this.handed.set(id, { obj: record, after: this.puts.get(id) ?? 0 });
      this.recordHeldForLists();
    };
    if (this.random() < 0.3) {
      this.tally.endedUnsaved += 1;
      endsWith();
      return;
    }
    const ticket = this.asked(id, this.hand(id, record));
    this.started(this.state.save(ticket.obj).then(() => {
      ticket.done = true;
      if (!ticket.skipped) ok(ticket.op !== null && ticket.ended, "a save ended without storage having answered a write of its own: " + id);
    }));
    this.recordHeldForLists();
    endsWith();
  }

  private open(id: string): void {
    if (this.dead(id)) {
      // Not a choice: the chat is being deleted, so it is not opened and nothing else is.
      this.started(
        this.state.open(id).then((opened) => {
          strictEqual(opened.kind, "ignored", "a chat that is being deleted was opened: " + id);
        })
      );
      return;
    }
    const choices = this.choices;
    // This open reads once, in the chat's turn among its reads, saves and renames: its read
    // is the one storage is given for that turn, stale or not.
    const read = this.askedRead(id);
    this.choices += 1;
    this.trace.push("open " + id + " (choice " + choices + ")");
    this.started(
      this.state.open(id).then((opened) => {
        this.trace.push("   opened " + id + ": " + opened.kind);
        if (opened.kind === "show") this.tally.shown += 1;
        else if (opened.kind === "ignored") this.tally.ignored += 1;
        else this.tally.unreadable += 1;
        try {
          this.checkOpen(id, choices, read, opened);
        } catch (err) {
          throw new Error(
            "open " + id + " (choice " + choices + ", read " + (read.op === null ? "not made" : read.op.seq) + ", choices now " + this.choices +
              ", holds " + this.holds(id) + ", tickets " + JSON.stringify(this.tickets.get(id) ?? []) +
              ", running " + this.running.has(id) + "): " + (err as Error).message
          );
        }
      })
    );
  }

  private leave(): void {
    this.choices += 1;
    this.trace.push("new chat (choice " + (this.choices - 1) + ")");
    this.state.leave();
  }

  private list(): void {
    const heldAtStart = new Map(IDS.filter((id) => this.holds(id)).map((id) => [id, this.heldObj(id)!] as const));
    const call = ++this.listCalls;
    this.listHeld.set(call, new Map(heldAtStart));
    const fails = call % 5 === 0;
    this.listFailure.set(call, fails);
    if (fails) this.tally.listFailuresPlanned += 1;
    this.trace.push("list");
    this.started(
      listContext.run(call, () => this.state.list()).then((answer: { chats: ChatRecord[]; stored: boolean }) => {
        this.checkList(call, answer, heldAtStart);
      })
    );
  }

  private remove(id: string): void {
    // A chat that is gone cannot be asked for. One whose deletion is under way can be: a
    // second request is that same deletion, and storage is not given a second operation.
    if (this.deleted.has(id)) return;
    if (this.deleting.has(id)) {
      this.trace.push("delete " + id + " again");
      this.started(
        this.state.deleteChat(id).then((ok) => {
          strictEqual(ok, this.deleteOutcome.get(id), "the delete answered differently from what storage did: " + id);
        })
      );
      return;
    }
    this.deleting.add(id);
    // The delete waits for every operation on the chat that was asked for before it: a save
    // or a rename whose turn comes after this is not written back, and one whose turn came
    // before it has been given to storage before the delete is made. What storage has not been
    // given by now is not written afterwards either, whether or not the delete succeeds.
    for (const turn of this.turns.get(id) ?? []) if (turn.op === null && turn.kind !== "read") turn.skipped = true;
    this.trace.push("delete " + id);
    this.started(
      this.state.deleteChat(id).then((ok) => {
        strictEqual(ok, this.deleteOutcome.get(id), "the delete answered differently from what storage did: " + id);
        // The generation of a deleted chat may end at any time afterwards, or not at all: the
        // chat is gone whatever it does.
      })
    );
  }

  private rename(id: string): void {
    if (this.deleted.has(id) || this.dead(id)) return;
    this.turn += 1;
    const title = "title " + this.turn;
    this.titles.set(id, title);
    // The page renames the record it has of the chat, as it does for the chat it shows, whether
    // or not the model holds one at this moment.
    const record = this.records.get(id);
    if (record !== undefined) record.title = title;
    this.shadow.get(id)!.title = title;
    const rename: Rename = { kind: "rename", title, after: this.last(id), earlier: !this.dead(id), started: false, skipped: this.dead(id), op: null, ended: false, replaced: false, landed: false, done: false, endedAt: 0 };
    // A rename asked for before an earlier one's turn has come replaces it, whatever title the
    // earlier one asked for: the earlier one is not written, and its turn is over.
    for (const turn of this.turns.get(id) ?? []) {
      if (turn.kind !== "rename" || turn.op !== null || turn.ended || turn.skipped) continue;
      turn.replaced = true;
      if (turn.started) turn.ended = true;
    }
    this.enqueue(id, rename);
    const renames = this.renames.get(id);
    if (renames === undefined) this.renames.set(id, [rename]);
    else renames.push(rename);
    this.trace.push("rename " + id);
    this.started(this.state.rename(id, title).then(() => {
      rename.done = true;
      if (!rename.skipped && !rename.replaced) ok(rename.op !== null && rename.ended, "a rename ended without storage having answered a write of its own: " + id);
    }));
  }

  private release(): void {
    const options = this.storage.releasable();
    if (options.length === 0) return;
    const op = options[Math.floor(this.random() * options.length)] as Op;
    const outcome: Outcome =
      op.kind === "list"
        ? this.listFailure.get(op.listCall ?? -1) === true
          ? "fail"
          : "ok"
        : this.random() < 0.2
          ? "fail"
          : "ok";
    this.trace.push(`end ${op.kind} ${op.id ?? ""}${outcome === "fail" ? " with a failure" : ""}`);
    op.settle(outcome);
  }

  private check(): void {
    const { state, storage } = this;
    this.recordHeldForLists();
    deepStrictEqual(storage.problems, [], "what the model asked of storage was wrong");
    deepStrictEqual(this.notices, this.expectedNotices, "the page was not told what it should have been told");
    for (const id of IDS) {
      strictEqual(state.isDead(id), this.dead(id), "the chats the model will not write are not the ones being deleted: " + id);
      // One operation at a time on a chat, apart from the delete that waits for none.
      const onChat = storage.open.filter((op) => op.id === id && op.kind !== "delete");
      ok(onChat.length <= 1, "two operations on " + id + " at once: " + onChat.map((op) => op.kind));
      ok(storage.open.filter((op) => op.id === id && op.kind === "delete").length <= 1, "two deletions of " + id + " at once");
      // A save whose turn came while the chat was not being deleted was given to storage, and
      // is the save that the put was given for; one that has ended without a put was not
      // written. The same holds for a rename. The turns asked for before a delete have all
      // ended, and been given to storage, by the time the delete is made, which is checked as
      // it is made.
      const tickets = this.tickets.get(id) ?? [];
      const renames = this.renames.get(id) ?? [];
      for (const ticket of tickets) {
        if (ticket.done && !ticket.skipped) ok(ticket.op !== null, "a save that ended was not given to storage: " + id);
      }
      for (const rename of renames) {
        if (rename.done && !rename.skipped && !rename.replaced) ok(rename.op !== null, "a rename that ended was not given to storage: " + id);
      }
      const held = state.heldRecord(id);
      if (this.deleted.has(id)) {
        ok(!storage.rows.has(id), "a deleted chat is in storage: " + id);
        strictEqual(held, undefined, "a deleted chat is held: " + id);
        continue;
      }
      const mine = this.heldObj(id);
      if (mine !== undefined) {
        strictEqual(held, mine, "the page does not hold the newest record of " + id);
        if (held === undefined) throw new Error("the page does not hold the newest record of " + id);
        // The record the page holds is what the page made of it, all of it.
        deepStrictEqual(held, this.titled(this.contentOf(mine, id), id), "the record the page holds is not what the page made of it: " + id);
        continue;
      }
      strictEqual(held, undefined, "the page holds a record of " + id + " that storage has taken");
      if (!this.tickets.has(id)) continue;
      // What storage holds is what the last write it took was asked to write — the page's
      // record as it was then, under the newest title asked for by then — and the title of
      // any rename that has been written since.
      const row = storage.rows.get(id);
      ok(row !== undefined, "a chat with nothing held is not in storage: " + id);
      const newest = [...(this.writes.get(id) ?? [])].reverse().find((write) => write.endedAt > 0);
      if (newest === undefined) throw new Error("a chat with nothing held was never written: " + id);
      const later = (this.renames.get(id) ?? []).filter((rename) => rename.landed && rename.endedAt > newest.endedAt).at(-1);
      deepStrictEqual(
        row,
        later === undefined ? newest.expected : { ...newest.expected, title: later.title },
        "storage holds something else than the last save of " + id
      );
    }
  }

  private checkOpen(id: string, choices: number, turn: Read, opened: Opened): void {
    const { storage } = this;
    if (choices + 1 !== this.choices || this.dead(id)) {
      // A later choice was made, or the chat is being deleted: nothing is shown, and nothing
      // is said. (A delete that failed leaves the chat whole, and an open that was in flight
      // then shows it.)
      strictEqual(opened.kind, "ignored", "a stale or deleted chat was opened: " + id);
      return;
    }
    // What this open read is what storage answered the read it was given for its turn: the
    // log's own copy of that answer.
    const read = storage.log.find((entry) => entry.op === turn.op);
    if (read === undefined) throw new Error("an open that was not stale read nothing: " + id);
    const held = this.heldObj(id);
    if (read.result === "failed") {
      // The stored copy could not be read: what the page holds is shown, and a chat it holds
      // nothing of cannot be shown. Either way the page is told why.
      if (held === undefined) {
        strictEqual(opened.kind, "unreadable", "a chat the page holds nothing of was not called unreadable: " + id);
        if (opened.kind !== "unreadable") throw new Error("a chat the page holds nothing of was shown: " + id);
        strictEqual(opened.notice, "Could not open this chat: storage failed", "an unreadable chat was opened without the reason: " + id);
        return;
      }
      if (opened.kind !== "show") throw new Error("a chat the page holds was not shown when its read failed: " + id);
      strictEqual(opened.record, held, "an older record was opened for " + id);
      deepStrictEqual(opened.record, this.titled(this.contentOf(held, id), id), "the record shown for " + id + " is not what the page made of it");
      strictEqual(opened.notice, "The saved copy of this chat could not be read; showing what this page still holds.", "a chat shown from memory was opened without saying so: " + id);
      return;
    }
    if (opened.kind !== "show") throw new Error("an open that was not stale was ignored: " + id);
    strictEqual(opened.notice, null, "a chat that was read was opened with a notice: " + id);
    if (held !== undefined) {
      strictEqual(opened.record, held, "an older record was opened for " + id);
      deepStrictEqual(opened.record, this.titled(this.contentOf(held, id), id), "the record shown for " + id + " is not what the page made of it");
    } else {
      // What is shown is the stored copy this open read — the log's own copy of what that read
      // answered, which the model was handed and may since have changed — under the latest
      // title a rename gave the chat.
      deepStrictEqual(opened.record, this.titled((read.result as ChatRecord | undefined) ?? null, id), "the record shown for " + id + " is not the one its own read answered with");
    }
  }

  /** The list shows exactly the stored chats its own read saw, with the records the page held
   *  when that read started or holds when it answers in their place, and without the chats
   *  that are being deleted. A read that failed says nothing about storage: only the records
   *  the page holds then are listed, and they are not the stored ones. */
  private checkList(call: number, answer: { chats: ChatRecord[]; stored: boolean }, heldAtStart: Map<string, ChatRecord>): void {
    const { storage } = this;
    // The read this answer is of: the one made for this list request, whichever answer came
    // first and whatever the rows it saw. A model that answers one request with another
    // request's copy is told so by the answer not being the one that read gave.
    const reads = storage.log.filter((entry) => entry.kind === "list" && entry.op.listCall === call && !this.listTaken.has(entry.op));
    if (reads.length === 0) throw new Error("a list answered without its own read");
    if (reads.length > 1) throw new Error("a list was given more than one read before it answered");
    const read = reads[0];
    if (read === undefined) throw new Error("a list answered without its own read");
    this.listTaken.add(read.op);
    const during = this.listHeld.get(call) ?? new Map(heldAtStart);
    this.listHeld.delete(call);
    this.tally.lists += 1;
    const readable = read.result !== "failed";
    if (!readable) this.tally.unreadableLists += 1;
    strictEqual(answer.stored, readable, "the answer does not say whether storage was read");
    // What each chat of the answer must be. A record the page holds now, or held when the read
    // started, is that record as the run's own copy of it stands at this moment; any other is
    // the stored record the read itself saw, as the log's own copy of that answer stands, under
    // the latest title a rename gave the chat. A record held when the read started and released
    // since is still in the answer of a read that succeeded.
    const stored = new Map<string, ChatRecord>();
    if (readable) for (const record of read.result as ChatRecord[]) stored.set(record.id, record);
    const expected = new Map<string, ChatRecord>();
    for (const id of IDS) {
      if (this.dead(id)) continue;
      const now = this.heldObj(id);
      if (now !== undefined) expected.set(id, this.titled(this.contentOf(now, id), id)!);
      else if (readable && during.has(id)) expected.set(id, this.titled(this.contentOf(during.get(id)!, id), id)!);
      else if (readable && stored.has(id)) expected.set(id, this.titled(stored.get(id)!, id)!);
    }
    deepStrictEqual(
      answer.chats.map((record) => record.id).sort(),
      [...expected.keys()].sort(),
      "the list is not what it should be"
    );
    for (let at = 1; at < answer.chats.length; at += 1) {
      ok(
        (answer.chats[at - 1] as ChatRecord).updatedAt >= (answer.chats[at] as ChatRecord).updatedAt,
        "the list is not in order of recency"
      );
    }
    for (const record of answer.chats) {
      const now = this.heldObj(record.id);
      if (now !== undefined) strictEqual(record, now, "the list shows another record of " + record.id);
      else if (readable && during.has(record.id)) strictEqual(record, during.get(record.id), "the list shows another record of " + record.id);
      deepStrictEqual(record, expected.get(record.id), "the list shows a record that is not what it should be: " + record.id);
    }
  }

}

vtest("the model keeps its guarantees over seeded sequences of held, failed and racing operations", async () => {
  const SEEDS = 400;
  const STEPS = 80;
  const total = { ended: 0, failed: 0, deletes: 0, failedDeletes: 0, shown: 0, ignored: 0, unreadable: 0, lists: 0, unreadableLists: 0, listFailuresPlanned: 0, deleted: 0, notices: 0, endedUnsaved: 0 };
  for (let seed = 1; seed <= SEEDS; seed += 1) {
    const scenario = new Scenario(generator(seed));
    try {
      for (let step = 0; step < STEPS; step += 1) await scenario.step();
      await scenario.settle();
    } catch (err) {
      const last = scenario.trace.slice(-40).join("\n");
      throw new Error("seed " + seed + ": " + (err as Error).message + "\n" + last);
    }
    const { log } = scenario.storage;
    const { tally } = scenario;
    total.ended += log.length;
    total.failed += log.filter((entry) => entry.result === "failed").length;
    total.deletes += log.filter((entry) => entry.kind === "delete").length;
    total.failedDeletes += log.filter((entry) => entry.kind === "delete" && entry.result === "failed").length;
    total.deleted += scenario.deleted.size;
    total.notices += scenario.notices.length;
    total.shown += tally.shown;
    total.ignored += tally.ignored;
    total.unreadable += tally.unreadable;
    total.lists += tally.lists;
    total.unreadableLists += tally.unreadableLists;
    total.listFailuresPlanned += tally.listFailuresPlanned;
    total.endedUnsaved += tally.endedUnsaved;
  }
  // The sequences must go through all of it, or the test would pass without trying.
  ok(total.ended > 10000, "too few operations ended: " + total.ended);
  ok(total.failed > 500, "too few operations failed: " + total.failed);
  ok(total.deletes > 250, "too few deletes: " + total.deletes);
  ok(total.failedDeletes > 20, "too few deletes failed: " + total.failedDeletes);
  ok(total.notices > 300, "too few failures were told to the page: " + total.notices);
  ok(total.endedUnsaved > 150, "too few generations ended without a save: " + total.endedUnsaved);
  ok(total.shown > 200, "too few chats were opened: " + total.shown);
  ok(total.ignored > 1000, "too few stale or deleted opens were ignored: " + total.ignored);
  ok(total.lists > 2000, "too few list reads: " + total.lists);
  // One list request in five is failed by its own number, whatever the pace and order of the
  // run: every failure planned for a request is the one its answer reports, and none other.
  ok(total.unreadableLists === total.listFailuresPlanned, "the failed list reads are not the ones planned: " + total.unreadableLists + " of " + total.listFailuresPlanned);
  ok(total.unreadableLists > 20, "too few list reads failed: " + total.unreadableLists);
  ok(total.deleted > 200 && total.deleted < 800, "chats were not kept and deleted in a fair share: " + total.deleted);
});

/** A model with a fault a conforming one cannot have: of two saves of a chat asked for while a
 *  turn of the chat is under way, the first makes no put and its chain goes on to the second,
 *  which makes the put; the first save's promise is answered only when that put has ended. */
class SkipsAQueuedPut extends ChatState {
  private asked = 0;
  constructor(storage: ChatStorage, notify: (text: string) => void, private readonly later: Promise<void>) {
    super(storage, notify);
  }
  override save(chat: ChatRecord): Promise<void> {
    this.asked += 1;
    const save = super.save(chat);
    return this.asked === 1 ? save.then(() => this.later) : save;
  }
}

/** A storage port that answers the first put of a chat without making it, and that tells when
 *  the put that follows it has ended. */
function dropsFirstPut(inner: FakeStorage, drop: boolean): { port: ChatStorage; later: Promise<void> } {
  const dropped = new Set<string>();
  let ended: () => void = () => {};
  const later = new Promise<void>((resolve) => {
    ended = resolve;
  });
  const port: ChatStorage = {
    getChat: (id) => inner.getChat(id),
    listChats: () => inner.listChats(),
    updateChat: (id, change) => inner.updateChat(id, change),
    deleteChat: (id) => inner.deleteChat(id),
    putChat: (record) => {
      if (drop && !dropped.has(record.id)) {
        dropped.add(record.id);
        return Promise.resolve();
      }
      return inner.putChat(record).then(() => ended());
    },
  };
  return { port, later };
}

/** The same sequence for a model that makes the first put and a model that does not: a read of
 *  a is held, two saves of a wait behind it, the read ends, a delete is asked for while the
 *  put that follows is under way, the put lands — which answers the first save's promise, the
 *  second save being exempt, for the delete has marked it — and the delete fails. */
async function putBetweenSaveAndDelete(make: (storage: FakeStorage, notify: (text: string) => void) => ChatState): Promise<Scenario> {
  const scenario = new Scenario(() => 0.5, make);
  const drive = scenario as unknown as {
    open(id: string): void;
    save(id: string): void;
    remove(id: string): void;
    quiesce(): Promise<void>;
    check(): void;
  };
  // Waits, across the harness's clock and the model's microtasks, for storage to be given the
  // operation of a kind: every task the model scheduled is run, however far ahead.
  const given = async (kind: Op["kind"]): Promise<void> => {
    for (;;) {
      await drive.quiesce();
      if (scenario.storage.open.some((op) => op.kind === kind)) return;
      const before = seen;
      await flush();
      if (runNextTask()) {
        await flush();
        continue;
      }
      if (seen !== before) continue;
      throw new Error("storage was not given the " + kind);
    }
  };
  drive.open("a");
  await given("get");
  drive.save("a");
  drive.save("a");
  // The read ends, and a put follows it.
  await ends(scenario.storage, 0, "ok");
  await given("put");
  drive.remove("a");
  await drive.quiesce();
  // The put lands, and the delete follows it.
  await ends(scenario.storage, 0, "ok");
  await given("delete");
  await ends(scenario.storage, 0, "fail");
  await drive.quiesce();
  return scenario;
}

vtest("the seeded oracle tells a save whose put is missing, though a later save's put is given to it and a delete comes between", async () => {
  const scenario = await putBetweenSaveAndDelete((storage, notify) => {
    const { port, later } = dropsFirstPut(storage, true);
    return new SkipsAQueuedPut(port, notify, later);
  });
  const drive = scenario as unknown as { check(): void };
  throws(() => drive.check(), /a put was given a record that is not the one of the save whose turn had come: a/);
});

vtest("the seeded oracle does not tell a model that makes that put and answers the save a turn later", async () => {
  const scenario = await putBetweenSaveAndDelete((storage, notify) => {
    const { port, later } = dropsFirstPut(storage, false);
    return new SkipsAQueuedPut(port, notify, later);
  });
  const drive = scenario as unknown as { check(): void };
  drive.check();
  deepStrictEqual(scenario.storage.problems, []);
});

/** The titles the updates that landed wrote, in the order they landed. */
const updateTitles = (storage: FakeStorage): string[] =>
  storage.log
    .filter((entry) => entry.kind === "update" && entry.result !== "failed")
    .map((entry) => (entry.result as ChatRecord).title);

tests("a rename whose title a later rename has replaced writes nothing: only the newest title is written", async (w) => {
  const a = chat("a", "one");
  await stored(w, a);
  // A read of the chat is in flight: a save and two renames wait for their turn behind it.
  const opening = w.state.open("a");
  await drain();
  await kinds(w.storage, ["get"]);
  const saving = w.state.save(a);
  const first = w.state.rename("a", "First");
  const second = w.state.rename("a", "Second");
  await drain();
  await kinds(w.storage, ["get"]);
  // The read ends: the save takes its turn, and puts the newest title.
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, ["put"]);
  await ends(w.storage, 0, "ok");
  strictEqual(w.storage.rows.get("a")?.title, "Second");
  // The first rename takes its turn: its title is no longer the latest, so it writes nothing,
  // and cannot put the older title back. The second rename takes its turn, and writes.
  await run(w.storage);
  deepStrictEqual(updateTitles(w.storage), ["Second"]);
  strictEqual(w.storage.rows.get("a")?.title, "Second");
  await answered(first);
  await answered(second);
  await answered(saving);
  await answered(opening);
  deepStrictEqual(w.notices, []);
  deepStrictEqual(w.storage.problems, []);
});

tests("a rename whose title a later rename has replaced does not leave the older title in storage when the newer one fails", async (w) => {
  const a = chat("a", "one");
  await stored(w, a);
  const opening = w.state.open("a");
  await drain();
  await kinds(w.storage, ["get"]);
  const saving = w.state.save(a);
  const first = w.state.rename("a", "First");
  const second = w.state.rename("a", "Second");
  await drain();
  // The read ends, the save puts the newest title, and that put lands.
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, ["put"]);
  await ends(w.storage, 0, "ok");
  await drain();
  // The first rename writes nothing; the update in flight is the second rename's, and it fails.
  await kinds(w.storage, ["update"]);
  await ends(w.storage, 0, "fail");
  await drain();
  await run(w.storage);
  // Storage keeps the newest title, which the save committed, and nothing put the older one
  // back.
  strictEqual(w.storage.rows.get("a")?.title, "Second");
  strictEqual(w.storage.log.filter((entry) => entry.kind === "update").length, 1);
  deepStrictEqual(updateTitles(w.storage), []);
  await answered(first);
  await answered(second);
  await answered(saving);
  await answered(opening);
  deepStrictEqual(w.notices, ["Could not rename this chat: storage failed"]);
  deepStrictEqual(w.storage.problems, []);
});

tests("a second request to delete a chat whose deletion is under way is that deletion, and the rename it cancelled is told of when it ends", async (w) => {
  await stored(w, chat("a", "one"));
  const deleting = w.state.deleteChat("a");
  await drain();
  await kinds(w.storage, ["delete"]);
  const renaming = w.state.rename("a", "New title");
  const again = w.state.deleteChat("a");
  // The second request is the deletion under way: storage is given no second operation, even
  // after every task the model has scheduled has run.
  const made = w.storage.seq;
  await drain();
  strictEqual(w.storage.seq, made);
  await kinds(w.storage, ["delete"]);
  await ends(w.storage, 0, "fail");
  await drain();
  await kinds(w.storage, []);
  strictEqual(await answered(deleting), false);
  strictEqual(await answered(again), false);
  await answered(renaming);
  deepStrictEqual(w.notices, ["Could not delete this chat: storage failed", RENAME_KEPT]);
  ok(!w.state.isDead("a"));
  deepStrictEqual(w.storage.problems, []);
});

tests("a second request to delete a chat whose deletion succeeds is that deletion, and the rename it cancelled is not told of", async (w) => {
  await stored(w, chat("a", "one"));
  const deleting = w.state.deleteChat("a");
  await drain();
  await kinds(w.storage, ["delete"]);
  const renaming = w.state.rename("a", "New title");
  const again = w.state.deleteChat("a");
  // The second request is the deletion under way: storage is given no second operation, even
  // after every task the model has scheduled has run.
  const made = w.storage.seq;
  await drain();
  strictEqual(w.storage.seq, made);
  await kinds(w.storage, ["delete"]);
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, []);
  strictEqual(await answered(deleting), true);
  strictEqual(await answered(again), true);
  await answered(renaming);
  deepStrictEqual(w.notices, []);
  ok(w.state.isDead("a"));
  strictEqual(w.storage.rows.get("a"), undefined);
  deepStrictEqual(w.storage.problems, []);
});

// The second deletion must be asked for after the first has ended and while the rename is
// still waiting for its turn. A delete that is made as a timer task comes after every turn
// that the end of the read releases, so this check is run against storage that is called at
// once, and against storage whose reads and writes are made as timer tasks but whose deletes
// are not.
for (const delay of [false, true]) {
  vtest(
    "a deletion asked for after the one that cancelled a rename does not take its place: the rename is told of when the first has ended" +
      (delay ? " (reads and writes made as timer tasks, deletes at once)" : ""),
    { timeout: 30_000 },
    async () => {
      const w = world(delay, ["getChat", "putChat", "listChats", "updateChat"]);
      const a = chat("a", "one");
      await stored(w, a);
      // A read is held, and a deletion is asked for behind it.
      const opening = w.state.open("a");
      await drain();
      await kinds(w.storage, ["get"]);
      const first = w.state.deleteChat("a");
      // Saves and a rename are asked for while the deletion waits: none of them is written, and
      // the rename is cancelled by the deletion that was under way when it was asked for.
      const saves = [w.state.save(a), w.state.save(a), w.state.save(a), w.state.save(a), w.state.save(a), w.state.save(a)];
      const renaming = w.state.rename("a", "New title");
      await drain();
      await kinds(w.storage, ["get"]);
      // The first deletion fails as soon as it is made, and a second deletion is asked for as
      // soon as the first has ended: before the turn of the rename, which is behind the saves.
      // The second deletion is left to the test to end.
      let failedOnce = false;
      w.storage.onMade = (op) => {
        if (op.kind !== "delete" || failedOnce) return;
        failedOnce = true;
        op.settle("fail");
      };
      let second: Promise<boolean> | undefined;
      const askedAgain = first.then(() => {
        second = w.state.deleteChat("a");
      });
      await ends(w.storage, 0, "ok");
      await drain();
      await kinds(w.storage, ["delete"]);
      await ends(w.storage, 0, "ok");
      await drain();
      await kinds(w.storage, []);
      await answered(askedAgain);
      strictEqual(await answered(first), false);
      strictEqual(await answered(second!), true);
      await answered(renaming);
      await answered(Promise.all(saves));
      await answered(opening);
      // The first deletion failed, so the rename is told of although the second took the chat.
      deepStrictEqual(w.notices, ["Could not delete this chat: storage failed", RENAME_KEPT]);
      strictEqual(w.storage.rows.get("a"), undefined);
      deepStrictEqual(w.storage.problems, []);
    },
  );
}

tests("a rename whose title a later rename asked for again before its turn is replaced all the same: the latest rename is the only one written", async (w) => {
  await stored(w, chat("a", "one"));
  // A read is held, and three renames are asked for behind it: the first and the last ask for
  // the same title.
  const opening = w.state.open("a");
  await drain();
  await kinds(w.storage, ["get"]);
  const first = w.state.rename("a", "A");
  const second = w.state.rename("a", "B");
  const third = w.state.rename("a", "A");
  await drain();
  await kinds(w.storage, ["get"]);
  await ends(w.storage, 0, "ok");
  await drain();
  // Storage is given one update: that of the latest rename, with the title that is the latest.
  await kinds(w.storage, ["update"]);
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, []);
  await answered(Promise.all([opening, first, second, third]));
  strictEqual(w.storage.rows.get("a")?.title, "A");
  deepStrictEqual(w.notices, []);
  deepStrictEqual(w.storage.problems, []);
});

tests("a rename of a chat storage has no copy of is told of once, however many renames were asked for", async (w) => {
  // The chat is only on the page: storage has no row for it. A read is held, and three renames
  // are asked for behind it: the first and the last ask for the same title.
  const opening = w.state.open("a");
  await drain();
  await kinds(w.storage, ["get"]);
  const first = w.state.rename("a", "A");
  const second = w.state.rename("a", "B");
  const third = w.state.rename("a", "A");
  await drain();
  await kinds(w.storage, ["get"]);
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, ["update"]);
  await ends(w.storage, 0, "ok");
  await drain();
  await kinds(w.storage, []);
  await answered(Promise.all([opening, first, second, third]));
  strictEqual(w.storage.rows.get("a"), undefined);
  deepStrictEqual(w.notices, [RENAME_MISSING]);
  deepStrictEqual(w.storage.problems, []);
});

tests("a rename of a chat that storage has no copy of says that the title was not saved, and a later save puts it", async (w) => {
  const a = chat("a", "one");
  // The chat is only on the page: storage has no row for it.
  const renaming = w.state.rename("a", "New title");
  await drain();
  await kinds(w.storage, ["update"]);
  await ends(w.storage, 0, "ok");
  await answered(renaming);
  strictEqual(w.storage.rows.get("a"), undefined);
  deepStrictEqual(w.notices, [RENAME_MISSING]);
  // The title is kept with the page, and the chat's next save puts it.
  const saving = w.state.save(a);
  await drain();
  await kinds(w.storage, ["put"]);
  await ends(w.storage, 0, "ok");
  await answered(saving);
  strictEqual(w.storage.rows.get("a")?.title, "New title");
  deepStrictEqual(w.notices, [RENAME_MISSING]);
  deepStrictEqual(w.storage.problems, []);
});

/** A model with a fault a conforming one cannot have: it takes its turn behind a read of the
 *  chat, but it writes every rename it was asked for, the older title of two asked for before
 *  either has been written included. */
function writesEveryRename(inner: ChatStorage, tell: (text: string) => void): ChatState {
  const reads = new Map<string, Promise<unknown>>();
  const turns = new Map<string, Promise<unknown>>();
  const port: ChatStorage = {
    getChat: (id) => {
      const reading = inner.getChat(id);
      reads.set(id, reading.catch(() => undefined));
      return reading;
    },
    listChats: () => inner.listChats(),
    updateChat: (id, change) => inner.updateChat(id, change),
    deleteChat: (id) => inner.deleteChat(id),
    putChat: (record) => inner.putChat(record),
  };
  return new (class extends ChatState {
    override rename(id: string, title: string): Promise<void> {
      const previous = turns.get(id) ?? reads.get(id) ?? Promise.resolve();
      const turn = previous.then(() => inner.updateChat(id, (stored) => ({ ...stored, title })));
      turns.set(id, turn);
      return turn.then(
        () => undefined,
        () => {
          tell("Could not rename this chat: storage failed");
        }
      );
    }
  })(port, tell);
}

/** A model with a fault a conforming one cannot have: a second request to delete a chat whose
 *  deletion is under way is given an operation of its own, ten timer tasks later. */
class DeletesAgainLater extends ChatState {
  private readonly asked = new Set<string>();
  constructor(private readonly inner: ChatStorage, notify: (text: string) => void) {
    super(inner, notify);
  }
  override deleteChat(id: string): Promise<boolean> {
    const first = !this.asked.has(id);
    this.asked.add(id);
    const deleting = super.deleteChat(id);
    if (first) return deleting;
    const again = (left: number): Promise<void> =>
      left <= 0
        ? this.inner.deleteChat(id).then(() => undefined)
        : new Promise<void>((resolve) => setTimeout(resolve, 0)).then(() => again(left - 1));
    return again(10).then(() => deleting);
  }
}

/** A conforming model that answers a later list before an earlier one: the answer of the first
 *  list is held until the second has answered. */
class ListsOutOfOrder extends ChatState {
  private firstAnswer: { answer: Promise<{ chats: ChatRecord[]; stored: boolean }>; release: () => void } | null = null;
  override list(): Promise<{ chats: ChatRecord[]; stored: boolean }> {
    const answer = super.list();
    if (this.firstAnswer === null) {
      let release = (): void => {};
      const wait = new Promise<void>((resolve) => {
        release = resolve;
      });
      this.firstAnswer = { answer, release: () => release() };
      return wait.then(() => answer);
    }
    const first = this.firstAnswer;
    this.firstAnswer = null;
    return answer.then((second) => {
      first.release();
      return second;
    });
  }
}

/** A model with a fault a conforming one cannot have: a request to delete a chat whose
 *  deletion is under way is given an operation of its own. */
class DeletesTwice extends ChatState {
  constructor(private readonly inner: ChatStorage, notify: (text: string) => void) {
    super(inner, notify);
  }
  override deleteChat(id: string): Promise<boolean> {
    const deleting = super.deleteChat(id);
    return this.inner.deleteChat(id).then(() => deleting);
  }
}

interface Scripted {
  open(id: string): void;
  list(): void;
  save(id: string): void;
  rename(id: string): void;
  remove(id: string): void;
  quiesce(): Promise<void>;
  check(): void;
}

vtest("the seeded oracle tells a model that writes a rename whose title a later rename had already replaced", async () => {
  const scenario = new Scenario(() => 0.5, (storage, notify) => writesEveryRename(storage, notify));
  const drive = scenario as unknown as Scripted;
  drive.save("a");
  await drive.quiesce();
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  // A read is held while two renames are asked for: the first one's title is replaced.
  drive.open("a");
  await drive.quiesce();
  drive.rename("a");
  drive.rename("a");
  await drive.quiesce();
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  // The first rename's turn has come: it writes the older title, though the turn it is taken
  // for is the one of the rename whose title is the latest.
  await ends(scenario.storage, 0, "ok");
  throws(() => drive.check(), /an update wrote another title than the one of the rename whose turn had come: a/);
});

vtest("the seeded oracle tells a model that is given a second operation for a deletion under way", async () => {
  const scenario = new Scenario(() => 0.5, (storage, notify) => new DeletesTwice(storage, notify));
  const drive = scenario as unknown as Scripted;
  drive.save("a");
  await drive.quiesce();
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  drive.remove("a");
  await drive.quiesce();
  // The faulty model gives its second operation when its first deletion has taken its turn:
  // that is waited for, whatever the pace of the model.
  await kinds(scenario.storage, ["delete", "delete"]);
  throws(() => drive.check(), /storage was given a second delete for a chat whose deletion was under way: a/);
});

vtest("the seeded oracle tells a model that is given a second operation for a deletion under way when it is asked for again, however late it makes it", async () => {
  const scenario = new Scenario(() => 0.5, (storage, notify) => new DeletesAgainLater(storage, notify));
  const drive = scenario as unknown as Scripted;
  drive.save("a");
  await drive.quiesce();
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  drive.remove("a");
  await drive.quiesce();
  await kinds(scenario.storage, ["delete"]);
  drive.remove("a");
  await drive.quiesce();
  // The second request is given an operation of its own, ten timer tasks later: it is waited
  // for.
  await kinds(scenario.storage, ["delete", "delete"]);
  throws(() => drive.check(), /storage was given a second delete for a chat whose deletion was under way: a/);
});

vtest("the seeded oracle does not tell a model that replaces the first of two renames asked for together and gives storage the update of the second, though storage has no copy of the chat", async () => {
  const scenario = new Scenario(() => 0.5, (storage, notify) => new ChatState(storage, notify));
  const drive = scenario as unknown as Scripted;
  // The chat is only on the page: storage has no row for it, so an update says nothing of the
  // title it was given for.
  drive.rename("a");
  drive.rename("a");
  await drive.quiesce();
  await kinds(scenario.storage, ["update"]);
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  drive.check();
  deepStrictEqual(scenario.storage.problems, []);
  deepStrictEqual(scenario.notices, [RENAME_MISSING]);
});

vtest("the seeded oracle tells a model that writes the first of two queued renames' update and omits the second when storage fails it, though storage has no copy of the chat", async () => {
  const scenario = new Scenario(() => 0.5, (storage, notify) => writesFirstQueuedRenameOnly(storage, notify));
  const drive = scenario as unknown as Scripted;
  drive.rename("a");
  drive.rename("a");
  await drive.quiesce();
  // The one update carries the first title while the second rename waits; storage fails it,
  // so the oracle must still tell that it was not the second rename's update.
  await kinds(scenario.storage, ["update"]);
  await ends(scenario.storage, 0, "fail");
  await drive.quiesce();
  throws(() => drive.check(), /an update asked storage for another title than the one of the rename whose turn had come/);
});

/** A model with a fault a conforming one cannot have: it schedules one more list read directly
 *  on storage as a timer task after its list answer, outside any list request. */
class ListsAgainOnTimer extends ChatState {
  constructor(private readonly inner: ChatStorage, tell: (text: string) => void) {
    super(inner, tell);
  }
  override list(): Promise<{ chats: ChatRecord[]; stored: boolean }> {
    return super.list().then((answer) => {
      setTimeout(() => {
        void this.inner.listChats();
      }, 0);
      return answer;
    });
  }
}

vtest("the seeded oracle runs a list read a model schedules after its answer before settlement ends", async () => {
  const scenario = new Scenario(() => 0.5, (storage, notify) => new ListsAgainOnTimer(storage, notify));
  const drive = scenario as unknown as Scripted;
  drive.list();
  await drive.quiesce();
  await kinds(scenario.storage, ["list"]);
  await ends(scenario.storage, 0, "ok");
  let failure: unknown = null;
  try {
    await scenario.settle();
  } catch (err) {
    failure = err;
  }
  ok(failure instanceof Error && /a list read was given without a list request to answer/.test(failure.message), "the list read made on a timer after the answer was not examined: " + String(failure));
});

/** A conforming model that delays its list read until a timer callback, and calls storage
 *  listChats directly from that callback. */
class ListAfterTimer extends ChatState {
  override list(): Promise<{ chats: ChatRecord[]; stored: boolean }> {
    return new Promise((resolve, reject) => {
      setTimeout(() => {
        super.list().then(resolve, reject);
      }, 0);
    });
  }
}

vtest("the seeded oracle keeps the list request of a conforming read made directly in a timer callback", async () => {
  const scenario = new Scenario(() => 0.5, (storage, notify) => new ListAfterTimer(storage, notify));
  const drive = scenario as unknown as Scripted;
  drive.save("a");
  await drive.quiesce();
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  drive.list();
  await drive.quiesce();
  await kinds(scenario.storage, ["list"]);
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  await scenario.settle();
  deepStrictEqual(scenario.storage.problems, []);
});

/** A model with a fault a conforming one cannot have: after it answers a reopen that showed
 *  a record, it puts that record to storage on a timer, outside any save. */
class PutsAfterOpenOnTimer extends ChatState {
  constructor(private readonly inner: ChatStorage, tell: (text: string) => void) {
    super(inner, tell);
  }
  override open(id: string): Promise<Opened> {
    return super.open(id).then((answer) => {
      if (answer.kind === "show" && answer.record !== null) {
        const record = answer.record;
        setTimeout(() => {
          void this.inner.putChat(record);
        }, 0);
      }
      return answer;
    });
  }
}

vtest("the seeded oracle checks what the final opens left after settlement", async () => {
  const scenario = new Scenario(() => 0.5, (storage, notify) => new PutsAfterOpenOnTimer(storage, notify));
  const drive = scenario as unknown as Scripted;
  drive.save("a");
  await drive.quiesce();
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  let failure: unknown = null;
  try {
    await scenario.settle();
  } catch (err) {
    failure = err;
  }
  ok(failure instanceof Error && /storage was given an operation that no turn was waiting for: put a/.test(failure.message), "the put made on a timer after the final open was not checked: " + String(failure));
});

/** A conforming model whose open answer is resolved through a finite timer. */
class OpensThroughTimer extends ChatState {
  override open(id: string): Promise<Opened> {
    return super.open(id).then(
      (answer) => new Promise<Opened>((resolve) => setTimeout(() => resolve(answer), 0))
    );
  }
}

vtest("a conforming model that answers an ignored open through a finite timer is awaited with its timer driven", async () => {
  reset();
  const storage = new FakeStorage();
  const notices: string[] = [];
  const state = watch(new OpensThroughTimer(storage, (text) => notices.push(text)));
  storage.isDead = (id) => state.isDead(id);
  const w = { storage, notices, state };
  await stored(w, chat("a", "one"));
  const deleting = state.deleteChat("a");
  await drain();
  await kinds(storage, ["delete"]);
  const opening = state.open("a");
  // The open is ignored at once; its answer still comes through a timer set by the model.
  strictEqual(await answered(opening).then((answer) => answer.kind), "ignored");
  await ends(storage, 0, "ok");
  strictEqual(await answered(deleting), true);
  deepStrictEqual(storage.problems, []);
});

vtest("a conforming model that answers through a finite timer is awaited with its timer driven", async () => {
  reset();
  const storage = new FakeStorage();
  const notices: string[] = [];
  const port: ChatStorage = {
    getChat: (id) => storage.getChat(id),
    putChat: (record) => storage.putChat(record),
    listChats: () => storage.listChats(),
    updateChat: (id, change) => storage.updateChat(id, change),
    deleteChat: (id) =>
      storage.deleteChat(id).then(
        () => new Promise<void>((resolve) => setTimeout(resolve, 0))
      ),
  };
  const state = watch(new ChatState(port, (text) => notices.push(text)));
  storage.isDead = (id) => state.isDead(id);
  const w = { storage, notices, state };
  await stored(w, chat("a", "one"));
  const deleting = state.deleteChat("a");
  await drain();
  await kinds(storage, ["delete"]);
  await ends(storage, 0, "ok");
  // The answer is resolved through a timer the model set after storage answered: awaiting it
  // directly would leave that timer queued; the helper drives the clock.
  strictEqual(await answered(deleting), true);
  deepStrictEqual(notices, []);
  deepStrictEqual(storage.problems, []);
});

/** A model with a fault a conforming one cannot have: of two renames asked for together it
 *  asks storage to change the row for the first title alone, after both were asked, and
 *  answers the later rename without an operation. */
function writesFirstQueuedRenameOnly(storage: FakeStorage, tell: (text: string) => void): ChatState {
  const asked = new Map<string, number>();
  return new (class extends ChatState {
    override rename(id: string, title: string): Promise<void> {
      const count = (asked.get(id) ?? 0) + 1;
      asked.set(id, count);
      if (count > 1) return Promise.resolve();
      return Promise.resolve()
        .then(() => storage.updateChat(id, (stored) => ({ ...stored, title })))
        .then(
          (row) => {
            if (row === undefined) tell(RENAME_MISSING);
          },
          () => {
            tell("Could not rename this chat: storage failed");
          }
        );
    }
  })(storage, tell);
}

/** A model with a fault a conforming one cannot have: when two lists are answered with different
 *  stored copies, each list returns the copy the other list's read saw. */
class ListsSwapped extends ChatState {
  private firstAnswer: Promise<{ chats: ChatRecord[]; stored: boolean }> | null = null;
  private secondAnswer: Promise<{ chats: ChatRecord[]; stored: boolean }> | null = null;
  override list(): Promise<{ chats: ChatRecord[]; stored: boolean }> {
    if (this.firstAnswer === null) {
      this.firstAnswer = super.list();
      const first = this.firstAnswer;
      return first.then(() => this.secondAnswer as Promise<{ chats: ChatRecord[]; stored: boolean }>);
    }
    const second = super.list();
    const first = this.firstAnswer;
    this.secondAnswer = second;
    return second.then(() => first);
  }
}

vtest("the seeded oracle tells a model that writes the first of two queued renames' no-op update and omits the second, though storage has no copy of the chat", async () => {
  const scenario = new Scenario(() => 0.5, (storage, notify) => writesFirstQueuedRenameOnly(storage, notify));
  const drive = scenario as unknown as Scripted;
  drive.rename("a");
  drive.rename("a");
  await drive.quiesce();
  // One read is made, for the first title, while both renames have been asked; the later
  // rename has no operation of its own.
  await kinds(scenario.storage, ["update"]);
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  throws(() => drive.check(), /an update asked storage for another title than the one of the rename whose turn had come/);
});

vtest("the seeded oracle tells a model that gives storage the update of a rename a later rename had already replaced, though storage has no copy of the chat", async () => {
  const scenario = new Scenario(() => 0.5, (storage, notify) => writesEveryRename(storage, notify));
  const drive = scenario as unknown as Scripted;
  drive.rename("a");
  drive.rename("a");
  await drive.quiesce();
  // The faulty model writes the first rename at once, and the second once the first has ended.
  await kinds(scenario.storage, ["update"]);
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  await kinds(scenario.storage, ["update"]);
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  throws(() => drive.check(), /storage was given an operation that no turn was waiting for: update a/);
});

vtest("the seeded oracle does not tell a model that answers a later list before an earlier one whose read failed", async () => {
  const scenario = new Scenario(() => 0.5, (storage, notify) => new ListsOutOfOrder(storage, notify));
  const drive = scenario as unknown as Scripted;
  drive.save("a");
  await drive.quiesce();
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  drive.list();
  await drive.quiesce();
  await ends(scenario.storage, 0, "fail");
  await drive.quiesce();
  drive.list();
  await drive.quiesce();
  // The second list's read succeeds, and that list answers first; the first one's answer,
  // which says that storage was not read, follows.
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  // What a check made when an answer came said, if it said anything, is raised here.
  await scenario.settle();
  deepStrictEqual(scenario.storage.problems, []);
});

vtest("the seeded oracle tells a model that answers two successful list reads with each other's stored copies", async () => {
  const scenario = new Scenario(() => 0.5, (storage, notify) => new ListsSwapped(storage, notify));
  const drive = scenario as unknown as Scripted;
  drive.save("a");
  await drive.quiesce();
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  // The first list read sees a; b is stored after that snapshot is taken, while the read is
  // still held, so the first answer also keeps b as the record this page held for it.
  drive.list();
  await drive.quiesce();
  drive.save("b");
  await drive.quiesce();
  await end(scenario.storage, "put", "ok");
  await drive.quiesce();
  // The second list read sees both. Its answer is given for the first and the first's for the
  // second.
  drive.list();
  await drive.quiesce();
  await kinds(scenario.storage, ["list", "list"]);
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  let failure: unknown = null;
  try {
    await scenario.settle();
  } catch (err) {
    failure = err;
  }
  ok(failure instanceof Error && /the list is not what it should be|the list shows another record of/.test(failure.message), "the swapped list answers were not told apart: " + String(failure));
});

vtest("the seeded oracle does not tell a model that takes a second request for a deletion under way as that same deletion", async () => {
  const scenario = new Scenario(() => 0.5, (storage, notify) => new ChatState(storage, notify));
  const drive = scenario as unknown as Scripted;
  drive.save("a");
  await drive.quiesce();
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  drive.remove("a");
  await drive.quiesce();
  // The deletion is under way: its operation is open in storage, whatever the pace of the model.
  await kinds(scenario.storage, ["delete"]);
  // The second request is the deletion under way: storage is given no second operation, even
  // after every task the model has scheduled has run.
  const made = scenario.storage.seq;
  drive.remove("a");
  await drive.quiesce();
  strictEqual(scenario.storage.seq, made);
  deepStrictEqual(scenario.storage.open.map((op) => op.kind), ["delete"]);
  await ends(scenario.storage, 0, "fail");
  await drive.quiesce();
  drive.check();
  deepStrictEqual(scenario.storage.problems, []);
});

vtest("the seeded oracle expects a rename of a chat storage has no copy of to be told to the page", async () => {
  const scenario = new Scenario(() => 0.5, (storage, notify) => new ChatState(storage, notify));
  const drive = scenario as unknown as Scripted;
  drive.rename("a");
  await drive.quiesce();
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  drive.check();
  deepStrictEqual(scenario.storage.problems, []);
  deepStrictEqual(scenario.notices, [RENAME_MISSING]);
});

vtest("the seeded oracle tells a model that says nothing when a rename finds no copy of the chat in storage", async () => {
  const scenario = new Scenario(() => 0.5, (storage) => new ChatState(storage, () => {}));
  const drive = scenario as unknown as Scripted;
  drive.rename("a");
  await drive.quiesce();
  await ends(scenario.storage, 0, "ok");
  await drive.quiesce();
  throws(() => drive.check(), /the page was not told what it should have been told/);
});
