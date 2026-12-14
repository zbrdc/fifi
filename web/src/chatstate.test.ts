import { test } from "node:test";
import { deepStrictEqual, ok, strictEqual } from "node:assert";
import { ChatState, type ChatStorage, type Opened } from "./chatstate.js";
import { newChatRecord, newUiMessage, type ChatRecord } from "./store.js";

type Outcome = "ok" | "fail";

interface Op {
  kind: "get" | "put" | "list" | "update" | "delete";
  id: string | null;
  seq: number;
  settle(outcome: Outcome): void;
}

const clone = <T>(value: T): T => structuredClone(value);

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
  readonly log: { kind: Op["kind"]; id: string | null; result: unknown }[] = [];
  /** What was found wrong with what the model asked of storage. */
  readonly problems: string[] = [];
  /** What the model says about a chat when an operation on it is made. */
  isDead: (id: string) => boolean = () => false;
  /** Called with every operation as it is made, before anything is answered. */
  onMade: (op: Op) => void = () => {};
  /** Called with every operation as it ends, with what it answered, before that is told. */
  onEnded: (op: Op, entry: { kind: Op["kind"]; id: string | null; result: unknown }) => void = () => {};
  private seq = 0;

  getChat(id: string): Promise<ChatRecord | undefined> {
    return this.park("get", id, () => clone(this.rows.get(id)));
  }

  putChat(chat: ChatRecord): Promise<unknown> {
    if (this.isDead(chat.id)) this.problems.push("put for a chat that is being deleted: " + chat.id);
    // What a transaction stores: the record as it was when the put was made.
    const value = clone(chat);
    return this.park("put", chat.id, () => {
      this.rows.set(chat.id, value);
      return value;
    });
  }

  listChats(): Promise<ChatRecord[]> {
    const snapshot = clone([...this.rows.values()]);
    return this.park("list", null, () => snapshot);
  }

  updateChat(id: string, change: (chat: ChatRecord) => ChatRecord): Promise<ChatRecord | undefined> {
    return this.park("update", id, () => {
      const current = this.rows.get(id);
      if (current === undefined) return undefined;
      const updated = clone(change(clone(current)));
      this.rows.set(id, updated);
      return updated;
    });
  }

  deleteChat(id: string): Promise<void> {
    return this.park("delete", id, () => {
      this.rows.delete(id);
      return undefined;
    });
  }

  private park<T>(kind: Op["kind"], id: string | null, apply: () => T): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      const op: Op = {
        kind,
        id,
        seq: ++this.seq,
        settle: (outcome: Outcome) => {
          const at = this.open.indexOf(op);
          if (at < 0) throw new Error("an operation ended twice: " + kind);
          if (id !== null && this.open.some((earlier, index) => index < at && earlier.id === id)) {
            throw new Error("an operation on " + id + " ran before an earlier one: " + kind);
          }
          this.open.splice(at, 1);
          if (outcome === "fail") {
            const entry = { kind, id, result: "failed" as const };
            this.log.push(entry);
            this.onEnded(op, entry);
            reject(new Error("storage failed"));
            return;
          }
          const result = apply();
          // What the log keeps is a copy of its own, taken when the operation ended: what the
          // model was handed, and may change afterwards, is not what expectations are read from.
          const entry = { kind, id, result: clone(result) };
          this.log.push(entry);
          this.onEnded(op, entry);
          resolve(result);
        },
      };
      this.open.push(op);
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

function world() {
  const storage = new FakeStorage();
  const notices: string[] = [];
  const state = new ChatState(storage, (text) => {
    notices.push(text);
  });
  storage.isDead = (id) => state.isDead(id);
  return { storage, notices, state };
}

/** Lets everything that is waiting on a promise run: the model does its work in microtasks. */
const drain = async (): Promise<void> => {
  for (let tick = 0; tick < 64; tick += 1) await Promise.resolve();
};

/** The operation in flight at `index`. */
function at(storage: FakeStorage, index: number): Op {
  const op = storage.open[index];
  if (op === undefined) throw new Error("no operation in flight at " + index);
  return op;
}

/** Ends every operation that can end now, oldest first, except those `keep` names, and lets
 *  the model run on after each. */
async function run(
  storage: FakeStorage,
  keep: (op: Op) => boolean = () => false,
  outcome: Outcome = "ok"
): Promise<void> {
  for (let ended = 0; ended < 1000; ended += 1) {
    const next = storage.releasable().find((op) => !keep(op));
    if (next === undefined) return;
    next.settle(outcome);
    await drain();
  }
  throw new Error("storage operations did not come to an end");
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

test("a save has landed only when its transaction has committed, and a failed one keeps the record", async () => {
  const w = world();
  const a = chat("a", "one");
  const saving = w.state.save(a);
  await drain();
  deepStrictEqual(w.storage.open.map((op) => op.kind), ["put"]);
  strictEqual(w.state.heldRecord("a"), a);
  // The list answers while the put is in flight: the record the page holds is listed.
  const listing = w.state.list();
  await drain();
  at(w.storage, w.storage.open.findIndex((op) => op.kind === "list")).settle("ok");
  const listed = await listing;
  strictEqual(listed.stored, true);
  strictEqual(listed.chats[0], a);
  // What the put stored is the record as it was when the put was made.
  a.messages.push(newUiMessage("assistant", "written after the put was made"));
  at(w.storage, 0).settle("ok");
  await saving;
  strictEqual(w.state.heldRecord("a"), undefined);
  deepStrictEqual(texts(w.storage.rows.get("a")), ["one"]);
  // A failed save leaves the record with the page and says so.
  const b = chat("b", "one");
  const failing = w.state.save(b);
  await drain();
  at(w.storage, 0).settle("fail");
  await failing;
  deepStrictEqual(w.notices, ["Could not save this chat: storage failed"]);
  strictEqual(w.state.heldRecord("b"), b);
  deepStrictEqual(w.storage.problems, []);
});

test("the saves of one chat run one after the other, and a read takes its turn among them", async () => {
  const w = world();
  const one = chat("a", "one");
  const two = chat("a", "two");
  const three = chat("a", "three");
  w.state.save(one);
  w.state.save(two);
  const opening = w.state.open("a");
  w.state.save(three);
  await drain();
  // The second save and the read wait for the first.
  deepStrictEqual(w.storage.open.map((op) => op.kind), ["put"]);
  await run(w.storage, (op) => op.kind === "get");
  deepStrictEqual(w.storage.open.map((op) => op.kind), ["get"]);
  // What the read saw is what the second save wrote, and the third save comes after it.
  at(w.storage, 0).settle("ok");
  await drain();
  deepStrictEqual(w.storage.open.map((op) => op.kind), ["put"]);
  const read = w.storage.log.find((entry) => entry.kind === "get")!.result as ChatRecord;
  deepStrictEqual(texts(read), ["two"]);
  // The open shows the record of the third save, which is ahead of storage.
  const opened = await opening;
  if (opened.kind !== "show") throw new Error("the chat was not shown: " + opened.kind);
  strictEqual(opened.record, three);
  await run(w.storage);
  deepStrictEqual(w.storage.rows.get("a"), three);
  strictEqual(w.state.heldRecord("a"), undefined);
});

test("a later save is not released when an earlier one lands", async () => {
  const w = world();
  const first = chat("a", "one");
  const second = chat("a", "two");
  w.state.save(first);
  w.state.save(second);
  await drain();
  at(w.storage, 0).settle("ok");
  await drain();
  strictEqual(w.state.heldRecord("a"), second);
  await run(w.storage);
  strictEqual(w.state.heldRecord("a"), undefined);
  deepStrictEqual(w.storage.rows.get("a"), second);
});

test("a later choice is not replaced by an older read", async () => {
  const w = world();
  await stored(w, chat("a", "one"));
  await stored(w, chat("b", "one"));
  const first = w.state.open("a");
  await drain();
  const second = w.state.open("b");
  await drain();
  await run(w.storage);
  deepStrictEqual(await first, { kind: "ignored" });
  const opened = await second;
  if (opened.kind !== "show") throw new Error("the chat was not shown: " + opened.kind);
  strictEqual(opened.record?.id, "b");
  // A new chat is a choice too.
  const third = w.state.open("a");
  await drain();
  w.state.leave();
  await run(w.storage);
  deepStrictEqual(await third, { kind: "ignored" });
});

test("a chat whose deletion is waiting is not opened, before or after its read", async () => {
  const w = world();
  await stored(w, chat("a", "one"));
  const opening = w.state.open("a");
  await drain();
  const deleting = w.state.deleteChat("a");
  await drain();
  // The delete is not made until the read has ended.
  deepStrictEqual(w.storage.open.map((op) => op.kind), ["get"]);
  // Asked for while the delete waits, the chat is not opened and no read is made.
  deepStrictEqual(await w.state.open("a"), { kind: "ignored" });
  deepStrictEqual(w.storage.open.map((op) => op.kind), ["get"]);
  await run(w.storage);
  deepStrictEqual(await opening, { kind: "ignored" });
  strictEqual(await deleting, true);
  ok(!w.storage.rows.has("a"));
});

test("a failed delete keeps what the save it skipped was carrying", async () => {
  const w = world();
  const first = chat("a", "one");
  const second = chat("a", "two");
  w.state.save(first);
  await drain();
  deepStrictEqual(w.storage.open.map((op) => op.kind), ["put"]);
  w.state.save(second);
  const deleting = w.state.deleteChat("a");
  await drain();
  await run(w.storage, (op) => op.kind === "delete");
  // The first save landed; the second was not written, for the chat was being deleted.
  deepStrictEqual(w.storage.open.map((op) => op.kind), ["delete"]);
  deepStrictEqual(w.storage.rows.get("a"), first);
  strictEqual(w.state.heldRecord("a"), second);
  at(w.storage, 0).settle("fail");
  strictEqual(await deleting, false);
  deepStrictEqual(w.notices, ["Could not delete this chat: storage failed"]);
  ok(!w.state.isDead("a"));
  // The newest record is what the list and a reopened chat show.
  const listing = w.state.list();
  await drain();
  await run(w.storage);
  strictEqual((await listing).chats[0], second);
  const opening = w.state.open("a");
  await drain();
  await run(w.storage);
  const opened = await opening;
  if (opened.kind !== "show") throw new Error("the chat was not shown: " + opened.kind);
  strictEqual(opened.record, second);
  deepStrictEqual(w.storage.problems, []);
});

test("a delete that succeeds leaves nothing, whatever ends afterwards", async () => {
  const w = world();
  const a = chat("a", "one");
  w.state.save(a);
  await drain();
  const deleting = w.state.deleteChat("a");
  await drain();
  await run(w.storage);
  strictEqual(await deleting, true);
  ok(!w.storage.rows.has("a"));
  strictEqual(w.state.heldRecord("a"), undefined);
  // A generation that ends after the chat is gone leaves nothing behind.
  w.state.runStarted(a);
  a.messages.push(newUiMessage("assistant", "late"));
  w.state.save(a);
  w.state.runEnded(a);
  await drain();
  deepStrictEqual(w.storage.open, []);
  strictEqual(w.state.heldRecord("a"), undefined);
  const listing = w.state.list();
  await drain();
  await run(w.storage);
  deepStrictEqual((await listing).chats, []);
  deepStrictEqual(await w.state.open("a"), { kind: "ignored" });
  deepStrictEqual(w.storage.problems, []);
});

test("a delete that succeeds while the chat is still generating holds nothing of it, before or after the generation ends", async () => {
  const w = world();
  const a = chat("a", "one");
  await stored(w, a);
  w.state.runStarted(a);
  a.messages.push(newUiMessage("assistant", "the reply so far"));
  const deleting = w.state.deleteChat("a");
  await drain();
  await run(w.storage);
  strictEqual(await deleting, true);
  ok(!w.storage.rows.has("a"));
  // The generation has not ended yet: the chat is gone, and nothing of it is held.
  strictEqual(w.state.heldRecord("a"), undefined);
  const listing = w.state.list();
  await drain();
  await run(w.storage);
  deepStrictEqual((await listing).chats, []);
  // The generation ends afterwards, and its record is saved: nothing is written or held.
  w.state.save(a);
  w.state.runEnded(a);
  await drain();
  deepStrictEqual(w.storage.open, []);
  strictEqual(w.state.heldRecord("a"), undefined);
  ok(!w.storage.rows.has("a"));
  deepStrictEqual(await w.state.open("a"), { kind: "ignored" });
  deepStrictEqual(w.storage.problems, []);
});

test("a list read that took its copy before a delete was asked for does not bring the chat back", async () => {
  const w = world();
  await stored(w, chat("a", "one"));
  const listing = w.state.list();
  await drain();
  const deleting = w.state.deleteChat("a");
  await drain();
  await run(w.storage);
  strictEqual(await deleting, true);
  const listed = await listing;
  strictEqual(listed.stored, true);
  deepStrictEqual(listed.chats, []);
});

test("a list read keeps a record released while it was in flight; a failed read offers only what the page holds", async () => {
  const w = world();
  const a = chat("a", "one");
  w.state.save(a);
  const listing = w.state.list();
  await drain();
  await run(w.storage);
  const listed = await listing;
  strictEqual(listed.stored, true);
  strictEqual(listed.chats[0], a);
  // A read that fails says nothing about storage: a released record cannot be opened, so it
  // is not offered.
  const failing = w.state.list();
  await drain();
  at(w.storage, w.storage.open.findIndex((op) => op.kind === "list")).settle("fail");
  const failed = await failing;
  strictEqual(failed.stored, false);
  deepStrictEqual(failed.chats, []);
  // What the page holds is offered.
  const b = chat("b", "one");
  w.state.save(b);
  const failingAgain = w.state.list();
  await drain();
  at(w.storage, w.storage.open.findIndex((op) => op.kind === "list")).settle("fail");
  const held = await failingAgain;
  strictEqual(held.stored, false);
  strictEqual(held.chats[0], b);
  await run(w.storage);
});

test("a generation's own record is what the list and a reopened chat show, and it is kept when the generation ends without a save", async () => {
  const w = world();
  const a = chat("a", "one");
  w.state.runStarted(a);
  const listing = w.state.list();
  await drain();
  await run(w.storage);
  const listed = await listing;
  strictEqual(listed.stored, true);
  strictEqual(listed.chats[0], a);
  const opening = w.state.open("a");
  await drain();
  await run(w.storage);
  const opened = await opening;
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

test("a delete that fails while a chat is generating keeps the reply the generation had produced", async () => {
  const w = world();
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
  deepStrictEqual(w.storage.open.map((op) => op.kind), ["delete"]);
  at(w.storage, 0).settle("fail");
  strictEqual(await deleting, false);
  strictEqual(w.state.heldRecord("a"), a);
  const opening = w.state.open("a");
  await drain();
  await run(w.storage);
  const opened = await opening;
  if (opened.kind !== "show") throw new Error("the chat was not shown: " + opened.kind);
  strictEqual(opened.record, a);
  ok(texts(opened.record).includes("the reply so far"));
  deepStrictEqual(w.storage.problems, []);
});

test("a rename takes its turn among the chat's saves, and a chat that is being deleted is not renamed", async () => {
  const w = world();
  const a = chat("a", "one");
  w.state.save(a);
  const renaming = w.state.rename("a", "New title");
  await drain();
  deepStrictEqual(w.storage.open.map((op) => op.kind), ["put"]);
  await run(w.storage);
  await renaming;
  strictEqual(w.storage.rows.get("a")!.title, "New title");
  strictEqual(a.title, "New title");
  deepStrictEqual(texts(w.storage.rows.get("a")), ["one"]);
  // A chat that is not stored is left alone; its next save carries the title.
  const b = chat("b", "one");
  const renamingB = w.state.rename("b", "Only here");
  await drain();
  await run(w.storage);
  await renamingB;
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
  deepStrictEqual(w.storage.open.map((op) => op.kind), ["update"]);
  await run(w.storage);
  await renamingD;
  strictEqual(await deletingD, true);
  ok(!w.storage.rows.has("d"));
  // A rename asked for while the delete waits is not made.
  const c = chat("c", "one");
  await stored(w, c);
  const deleting = w.state.deleteChat("c");
  await drain();
  const late = w.state.rename("c", "Too late");
  await drain();
  deepStrictEqual(w.storage.open.map((op) => op.kind), ["delete"]);
  await run(w.storage);
  await late;
  strictEqual(await deleting, true);
  ok(!w.storage.rows.has("c"));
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

/** One save the scenario asked for: whether it can still be written, whether storage has
 *  been asked to write it, and whether that write has ended with success. */
interface Ticket {
  skipped: boolean;
  made: boolean;
  landed: boolean;
  /** The save has ended. */
  done: boolean;
}

/** One put storage was asked for: the save it writes, what it must write, and when it ended. */
interface Write {
  ticket: Ticket;
  expected: ChatRecord;
  endedAt: number;
}

/** One rename the scenario asked for, and when storage wrote it. */
interface Rename {
  title: string;
  skipped: boolean;
  made: boolean;
  landed: boolean;
  endedAt: number;
}

/**
 * One seeded run: a few chats, each with one record that is changed in place as the page
 * changes it, driven through saves, generations, opens, list reads, deletes and renames while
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
  readonly titles = new Map<string, string>();
  /** What was done, in order, for the report of a sequence that fails. */
  readonly trace: string[] = [];
  private readonly waiting: Promise<unknown>[] = [];
  /** What went wrong in something the scenario started, raised in the step it went wrong in. */
  private failure: Error | null = null;
  /** Every save asked for a chat, in the order they were asked. */
  private readonly tickets = new Map<string, Ticket[]>();
  /** Every put storage was asked for, by chat, in the order they were asked for. */
  private readonly writes = new Map<string, Write[]>();
  private readonly written = new WeakMap<Op, Write>();
  /** Every rename asked for, by chat, in the order they were asked for. */
  private readonly renames = new Map<string, Rename[]>();
  private readonly writtenRename = new WeakMap<Op, Rename>();
  /** How many opens of a chat have been asked for: each of them reads once, and the reads
   *  of a chat are made one after the other, in the order the opens were asked for. */
  private readonly opensAsked = new Map<string, number>();
  /** How many operations have ended, to tell what ended after what. */
  private ended = 0;
  private readonly deleteOutcome = new Map<string, boolean>();
  private choices = 0;
  private turn = 0;
  /** How many list reads have answered, to tell which one each answer belongs to. */
  private listAnswers = 0;
  /** What the sequence went through, to tell that the seeded runs are not empty of it. */
  readonly tally = { shown: 0, ignored: 0, unreadable: 0, lists: 0, unreadableLists: 0 };

  constructor(private readonly random: () => number) {
    this.state = new ChatState(this.storage, (text) => {
      this.notices.push(text);
    });
    this.storage.isDead = (id) => this.dead(id);
    this.storage.onMade = (op) => {
      if (op.id === null) return;
      if (op.kind === "put") {
        // The saves of a chat are written one after the other, in the order they were asked:
        // this put writes the oldest one that can still be written and has not been given to
        // storage yet. What it must write is the page's record as it is now — the page changes
        // its record in place, so a put that is asked for late carries the later changes —
        // under the newest title asked for by now.
        const ticket = (this.tickets.get(op.id) ?? []).find((candidate) => !candidate.skipped && !candidate.made);
        if (ticket === undefined) {
          this.storage.problems.push("a put was made for a chat with no save waiting to be written: " + op.id);
          return;
        }
        ticket.made = true;
        const shadow = this.shadow.get(op.id)!;
        const title = this.titles.get(op.id);
        const write: Write = { ticket, expected: { ...clone(shadow), title: title ?? shadow.title }, endedAt: 0 };
        this.written.set(op, write);
        const writes = this.writes.get(op.id);
        if (writes === undefined) this.writes.set(op.id, [write]);
        else writes.push(write);
        return;
      }
      if (op.kind !== "update") return;
      const rename = (this.renames.get(op.id) ?? []).find((candidate) => !candidate.skipped && !candidate.made);
      if (rename === undefined) {
        this.storage.problems.push("a rename was written for a chat with no rename waiting: " + op.id);
        return;
      }
      rename.made = true;
      this.writtenRename.set(op, rename);
    };
    this.storage.onEnded = (op, entry) => {
      if (entry.result === "failed") {
        // Every operation that fails is told to the page, and the page is told in the order
        // they failed.
        if (entry.kind === "put") this.expectedNotices.push("Could not save this chat: storage failed");
        else if (entry.kind === "delete") this.expectedNotices.push("Could not delete this chat: storage failed");
        else if (entry.kind === "update") this.expectedNotices.push("Could not rename this chat: storage failed");
        if (entry.kind !== "delete" || entry.id === null) return;
        // A delete that failed leaves the chat whole.
        this.deleting.delete(entry.id);
        this.deleteOutcome.set(entry.id, false);
        return;
      }
      if (entry.kind === "put") {
        const write = this.written.get(op);
        if (write === undefined) return;
        // What storage was asked to write, and has written, is what the run expected of it.
        deepStrictEqual(entry.result, write.expected, "a put wrote something else than the chat's record as it was when storage was asked to write it: " + entry.id);
        write.ticket.landed = true;
        write.endedAt = ++this.ended;
        return;
      }
      if (entry.kind === "update") {
        const rename = this.writtenRename.get(op);
        if (rename === undefined) return;
        rename.landed = true;
        rename.endedAt = ++this.ended;
        return;
      }
      if (entry.kind !== "delete" || entry.id === null) return;
      // A delete that ended has removed the chat.
      this.deleting.delete(entry.id);
      this.deleteOutcome.set(entry.id, true);
      this.deleted.add(entry.id);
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
    await drain();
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
    await run(this.storage);
    await Promise.all(this.waiting);
    await drain();
    if (this.failure !== null) throw this.failure;
    this.check();
    for (const id of IDS) {
      if (this.deleted.has(id)) continue;
      // What a reopened chat shows is the newest record: the one the page holds, or storage's.
      const opening = this.state.open(id);
      await drain();
      await run(this.storage);
      const opened = await opening;
      if (opened.kind !== "show") throw new Error("a chat that was not deleted cannot be opened: " + id);
      if (this.holds(id)) strictEqual(opened.record, this.records.get(id));
      else if (this.storage.rows.has(id)) deepStrictEqual(opened.record, this.storage.rows.get(id));
      else strictEqual(opened.record, null);
    }
  }

  /** Something the scenario started and that is checked when it answers. */
  private started(promise: Promise<unknown>): void {
    this.waiting.push(
      promise.catch((err: unknown) => {
        if (this.failure === null) this.failure = err as Error;
      })
    );
  }

  /** A chat that is being deleted, or is gone, takes no new turn and is not written back. */
  private dead(id: string): boolean {
    return this.deleting.has(id) || this.deleted.has(id);
  }

  /** Whether the page must hold the chat's newest record ahead of storage: a generation's own
   *  record, or a record whose newest save has not been written with success. A save that was
   *  asked for while the chat was being deleted is never written, so its record stays held. */
  private holds(id: string): boolean {
    if (this.deleted.has(id)) return false;
    if (this.running.has(id)) return true;
    const newest = this.tickets.get(id)?.at(-1);
    return newest !== undefined && !(newest.made && newest.landed);
  }

  /** A save is asked for a chat. */
  private asked(id: string): Ticket {
    // A save asked for while the chat is being deleted, or after it is gone, is never written.
    const ticket: Ticket = { skipped: this.dead(id), made: false, landed: false, done: false };
    const tickets = this.tickets.get(id);
    if (tickets === undefined) this.tickets.set(id, [ticket]);
    else tickets.push(ticket);
    return ticket;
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
    const ticket = this.asked(id);
    this.trace.push("save " + id);
    this.started(this.state.save(record).then(() => { ticket.done = true; }));
  }

  private startRun(id: string): void {
    if (this.deleted.has(id) || this.running.has(id) || this.dead(id)) return;
    this.running.add(id);
    this.trace.push("generation starts for " + id);
    this.state.runStarted(this.records.get(id)!);
  }

  private endRun(id: string): void {
    if (!this.running.delete(id)) return;
    const record = this.records.get(id)!;
    this.turn += 1;
    record.updatedAt = this.turn;
    const shadow = this.shadow.get(id)!;
    shadow.updatedAt = this.turn;
    shadow.title = this.titles.get(id) ?? shadow.title;
    const ticket = this.asked(id);
    this.trace.push("generation ends for " + id);
    this.started(this.state.save(record).then(() => { ticket.done = true; }));
    this.state.runEnded(record);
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
    // This open reads once. The reads of a chat are made one after the other, in the order
    // the opens were asked for, and end in that order: its read is the next one to end after
    // those of the opens asked for before it, stale or not.
    const reads = this.opensAsked.get(id) ?? 0;
    this.opensAsked.set(id, reads + 1);
    this.choices += 1;
    this.trace.push("open " + id + " (choice " + choices + ")");
    this.started(
      this.state.open(id).then((opened) => {
        this.trace.push("   opened " + id + ": " + opened.kind);
        if (opened.kind === "show") this.tally.shown += 1;
        else if (opened.kind === "ignored") this.tally.ignored += 1;
        else this.tally.unreadable += 1;
        try {
          this.checkOpen(id, choices, reads, opened);
        } catch (err) {
          throw new Error(
            "open " + id + " (choice " + choices + ", read " + reads + ", choices now " + this.choices +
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
    const heldAtStart = new Map(IDS.filter((id) => this.holds(id)).map((id) => [id, this.records.get(id)!] as const));
    this.trace.push("list");
    this.started(
      this.state.list().then((answer) => {
        this.checkList(answer, heldAtStart);
      })
    );
  }

  private remove(id: string): void {
    // The row of a chat that is being deleted is gone, so it cannot be asked for twice.
    if (this.deleted.has(id) || this.deleting.has(id)) return;
    this.deleting.add(id);
    // A save that has not been given to storage yet is not written back: its turn comes while
    // the delete is waited for, and the delete itself waits for every operation on the chat
    // that was asked for before it.
    for (const ticket of this.tickets.get(id) ?? []) if (!ticket.made) ticket.skipped = true;
    for (const rename of this.renames.get(id) ?? []) if (!rename.made) rename.skipped = true;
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
    // The record the page holds, if it holds one, is renamed with it.
    if (this.holds(id)) this.shadow.get(id)!.title = title;
    const rename: Rename = { title, skipped: this.deleting.has(id), made: false, landed: false, endedAt: 0 };
    const renames = this.renames.get(id);
    if (renames === undefined) this.renames.set(id, [rename]);
    else renames.push(rename);
    this.trace.push("rename " + id);
    this.started(this.state.rename(id, title));
  }

  private release(): void {
    const options = this.storage.releasable();
    if (options.length === 0) return;
    const op = options[Math.floor(this.random() * options.length)] as Op;
    const outcome: Outcome = this.random() < 0.2 ? "fail" : "ok";
    this.trace.push(`end ${op.kind} ${op.id ?? ""}${outcome === "fail" ? " with a failure" : ""}`);
    op.settle(outcome);
  }

  private check(): void {
    const { state, storage } = this;
    deepStrictEqual(storage.problems, [], "what the model asked of storage was wrong");
    deepStrictEqual(this.notices, this.expectedNotices, "the page was not told what it should have been told");
    for (const id of IDS) {
      strictEqual(state.isDead(id), this.dead(id), "the chats the model will not write are not the ones being deleted: " + id);
      // One operation at a time on a chat, apart from the delete that waits for none.
      const onChat = storage.open.filter((op) => op.id === id && op.kind !== "delete");
      ok(onChat.length <= 1, "two operations on " + id + " at once: " + onChat.map((op) => op.kind));
      // A save that has ended was given to storage, unless the chat was being deleted or gone.
      for (const ticket of this.tickets.get(id) ?? []) {
        if (ticket.done && !ticket.skipped) ok(ticket.made, "a save that ended was not given to storage: " + id);
      }
      const held = state.heldRecord(id);
      if (this.deleted.has(id)) {
        ok(!storage.rows.has(id), "a deleted chat is in storage: " + id);
        strictEqual(held, undefined, "a deleted chat is held: " + id);
        continue;
      }
      if (this.holds(id)) {
        strictEqual(held, this.records.get(id), "the page does not hold the newest record of " + id);
        if (held === undefined) throw new Error("the page does not hold the newest record of " + id);
        // The record the page holds is what the page made of it, all of it.
        deepStrictEqual(held, this.shadow.get(id), "the record the page holds is not what the page made of it: " + id);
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

  private checkOpen(id: string, choices: number, reads: number, opened: Opened): void {
    const { storage } = this;
    if (choices + 1 !== this.choices || this.dead(id)) {
      // A later choice was made, or the chat is being deleted: nothing is shown, and nothing
      // is said. (A delete that failed leaves the chat whole, and an open that was in flight
      // then shows it.)
      strictEqual(opened.kind, "ignored", "a stale or deleted chat was opened: " + id);
      return;
    }
    const read = storage.log.filter((entry) => entry.kind === "get" && entry.id === id)[reads];
    if (read === undefined) throw new Error("an open that was not stale read nothing: " + id);
    if (read.result === "failed") {
      // The stored copy could not be read: what the page holds is shown, and a chat it holds
      // nothing of cannot be shown. Either way the page is told why.
      if (!this.holds(id)) {
        strictEqual(opened.kind, "unreadable", "a chat the page holds nothing of was not called unreadable: " + id);
        if (opened.kind !== "unreadable") throw new Error("a chat the page holds nothing of was shown: " + id);
        strictEqual(opened.notice, "Could not open this chat: storage failed", "an unreadable chat was opened without the reason: " + id);
        return;
      }
      if (opened.kind !== "show") throw new Error("a chat the page holds was not shown when its read failed: " + id);
      strictEqual(opened.record, this.records.get(id), "an older record was opened for " + id);
      deepStrictEqual(opened.record, this.shadow.get(id), "the record shown for " + id + " is not what the page made of it");
      strictEqual(opened.notice, "The saved copy of this chat could not be read; showing what this page still holds.", "a chat shown from memory was opened without saying so: " + id);
      return;
    }
    if (opened.kind !== "show") throw new Error("an open that was not stale was ignored: " + id);
    strictEqual(opened.notice, null, "a chat that was read was opened with a notice: " + id);
    if (this.holds(id)) {
      strictEqual(opened.record, this.records.get(id), "an older record was opened for " + id);
      deepStrictEqual(opened.record, this.shadow.get(id), "the record shown for " + id + " is not what the page made of it");
    } else if (storage.rows.has(id)) deepStrictEqual(opened.record, storage.rows.get(id));
    else strictEqual(opened.record, null);
  }

  /** The list shows exactly the stored chats its own read saw, with the records the page held
   *  when that read started or holds when it answers in their place, and without the chats
   *  that are being deleted. A read that failed says nothing about storage: only the records
   *  the page holds then are listed, and they are not the stored ones. */
  private checkList(answer: { chats: ChatRecord[]; stored: boolean }, heldAtStart: Map<string, ChatRecord>): void {
    const { storage } = this;
    const read = storage.log.filter((entry) => entry.kind === "list")[this.listAnswers];
    if (read === undefined) throw new Error("a list answered without a read");
    this.listAnswers += 1;
    this.tally.lists += 1;
    const readable = read.result !== "failed";
    if (!readable) this.tally.unreadableLists += 1;
    strictEqual(answer.stored, readable, "the answer does not say whether storage was read");
    // What each chat of the answer must be. A record the page held when the read started, or
    // holds now, is the page's own record as the run's copy of it stands at this moment; any
    // other is the stored record the read itself saw, as the log's own copy of that answer
    // stands. A record held when the read started and released since is still in the answer
    // of a read that succeeded.
    const stored = new Map<string, ChatRecord>();
    if (readable) for (const record of read.result as ChatRecord[]) stored.set(record.id, record);
    const expected = new Map<string, ChatRecord>();
    for (const id of IDS) {
      if (this.dead(id)) continue;
      if (this.holds(id) || (readable && heldAtStart.has(id))) expected.set(id, this.shadow.get(id)!);
      else if (readable && stored.has(id)) expected.set(id, stored.get(id)!);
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
      if (this.holds(record.id) || heldAtStart.has(record.id)) {
        strictEqual(record, this.records.get(record.id), "the list shows another record of " + record.id);
      }
      deepStrictEqual(record, expected.get(record.id), "the list shows a record that is not what it should be: " + record.id);
    }
  }

}

test("the model keeps its guarantees over seeded sequences of held, failed and racing operations", async () => {
  const SEEDS = 400;
  const STEPS = 80;
  const total = { ended: 0, failed: 0, deletes: 0, failedDeletes: 0, shown: 0, ignored: 0, unreadable: 0, lists: 0, unreadableLists: 0, deleted: 0, notices: 0 };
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
  }
  // The sequences must go through all of it, or the test would pass without trying.
  ok(total.ended > 10000, "too few operations ended: " + total.ended);
  ok(total.failed > 500, "too few operations failed: " + total.failed);
  ok(total.deletes > 250, "too few deletes: " + total.deletes);
  ok(total.failedDeletes > 20, "too few deletes failed: " + total.failedDeletes);
  ok(total.notices > 300, "too few failures were told to the page: " + total.notices);
  ok(total.shown > 200, "too few chats were opened: " + total.shown);
  ok(total.ignored > 1000, "too few stale or deleted opens were ignored: " + total.ignored);
  ok(total.lists > 2000, "too few list reads: " + total.lists);
  ok(total.unreadableLists > 200, "too few list reads failed: " + total.unreadableLists);
  ok(total.deleted > 200 && total.deleted < 800, "chats were not kept and deleted in a fair share: " + total.deleted);
});
