/**
 * The saved state of the chats: what the page holds ahead of storage, the order in which one
 * chat's storage operations run, which chats are being deleted, and which record a read that
 * comes back late may still show. No DOM, and no storage of its own: the storage is given to
 * it, so the page and the tests drive the same model.
 */
import { DeadChats } from "./deadchats.js";
import type { ChatRecord } from "./store.js";

/** What the model needs of storage. Each call is one transaction, and what it did has landed
 *  when the promise it returns has resolved. */
export interface ChatStorage {
  getChat(id: string): Promise<ChatRecord | undefined>;
  putChat(chat: ChatRecord): Promise<unknown>;
  listChats(): Promise<ChatRecord[]>;
  updateChat(id: string, change: (chat: ChatRecord) => ChatRecord): Promise<ChatRecord | undefined>;
  deleteChat(id: string): Promise<void>;
}

/** What an open came to. */
export type Opened =
  /** A later choice was made, or the chat is being deleted: nothing is shown and nothing is said. */
  | { kind: "ignored" }
  /** The stored copy could not be read and the page holds nothing of the chat: the view stays. */
  | { kind: "unreadable"; notice: string }
  /** The record to show; null when neither storage nor the page has the chat. */
  | { kind: "show"; record: ChatRecord | null; notice: string | null };

const reasonOf = (err: unknown): string => (err instanceof Error ? err.message : String(err));

export class ChatState {
  private readonly dead = new DeadChats();
  /** The latest record the page has handed over for a chat that storage has not been given
   *  since: the record a generation left, and the record of a save that has not landed. Such a
   *  record is what the list and a reopened chat show; it is released by the first write of
   *  that very record that storage was given after the record was handed over and that landed,
   *  once no other save of that record is still to come, and then the stored one is used
   *  again. `after` is how many writes of the chat storage had been given when the record was
   *  handed over. */
  private readonly unsaved = new Map<string, { record: ChatRecord; after: number }>();
  /** The saves of each chat that have not ended yet: waiting for their turn, under way, or not
   *  answered. While a save of a record that will still be written is among them the record
   *  stays with the page: a save still to come writes the record as it is when its turn
   *  comes, which may be more than what an earlier write carried. A save that a delete has
   *  cancelled writes nothing, and so does not keep the record. */
  private readonly openSaves = new Map<string, { record: ChatRecord; wait: { cancelled: boolean } }[]>();
  /** How many writes of a chat storage has been given. */
  private readonly puts = new Map<string, number>();
  /** The saves and renames of each chat whose turn has not come yet, in the order they were
   *  asked for. */
  private readonly waiting = new Map<string, { cancelled: boolean; deletion: Promise<boolean> | undefined }[]>();
  private readonly saves = new Map<string, Promise<void>>();
  /** The latest title a rename gave a chat: a write that comes after the rename must not put
   *  the older one back. Kept for the life of the page: a title is a few characters, and a
   *  save that comes later must still put the newest one. */
  private readonly titles = new Map<string, string>();
  /** How many renames have been asked for of a chat: a rename whose number is not the latest
   *  when its turn comes was replaced by a later one, whatever titles they asked for. */
  private readonly renames = new Map<string, number>();
  /** The deletion of each chat that is under way. A chat whose deletion is under way is being
   *  deleted: a second request is that same deletion. */
  private readonly deletions = new Map<string, Promise<boolean>>();
  /** The record of every chat that is generating. */
  private readonly running = new Map<string, ChatRecord>();
  /** Each list read waiting for storage, with the records the page held while it waited:
   *  an answer keeps a chat saved after the read took its copy, even once its save has landed
   *  and released it, so a later pending read cannot hide that chat. */
  private readonly listReads = new Set<Map<string, ChatRecord>>();
  /** The chats that are gone from storage. Nothing of them is held or written any more. */
  private readonly removed = new Set<string>();
  /** How many times the view has been asked to show a chat or a new chat. A read that is
   *  answered after a later choice was made does not replace it. */
  private navigation = 0;

  constructor(
    private readonly storage: ChatStorage,
    private readonly notify: (text: string) => void
  ) {}

  /** A chat whose deletion is waiting, or done, takes no new turn and is not written back. */
  isDead(id: string): boolean {
    return this.dead.has(id);
  }

  /** A generation has taken a chat as its own record: the page holds that record from now on,
   *  under the latest title a rename gave the chat, whatever title the record was made with. A
   *  chat whose deletion is waiting, or is done, takes no new generation: nothing of it is
   *  held from then on. */
  runStarted(chat: ChatRecord): void {
    if (this.isDead(chat.id)) return;
    const title = this.titles.get(chat.id);
    if (title !== undefined) chat.title = title;
    this.running.set(chat.id, chat);
    this.noteHeld(chat);
  }

  /** A generation has ended. Its record is the newest one the page has for the chat, and storage
   *  has not been given it: a write that is already under way carries what the record was when
   *  storage was given it. The record is held until a write of that very record, given to
   *  storage after this, has landed — one that was waiting for its turn when the generation
   *  ended writes the record as it is now. A chat whose deletion is waiting keeps its record
   *  the same way — the delete may fail, and the chat is then whole again with a reply that was
   *  never saved — and a chat that is gone holds nothing. */
  runEnded(chat: ChatRecord): void {
    const id = chat.id;
    if (this.running.get(id) !== chat) return;
    this.running.delete(id);
    if (this.removed.has(id)) return;
    this.unsaved.set(id, { record: chat, after: this.puts.get(id) ?? 0 });
    this.noteHeld(chat);
  }

  /** The record this page holds ahead of storage for a chat: a generation's own record, or a
   *  record whose last save has not landed. */
  heldRecord(id: string): ChatRecord | undefined {
    return this.running.get(id) ?? this.unsaved.get(id)?.record;
  }

  /** A record the page holds now: keep it with every list read still waiting. */
  private noteHeld(chat: ChatRecord): void {
    const held = this.running.get(chat.id) ?? chat;
    for (const seen of this.listReads) seen.set(chat.id, held);
  }

  /** The records this page holds that are ahead of storage, or are not in it at all. */
  private held(): Map<string, ChatRecord> {
    const held = new Map<string, ChatRecord>();
    for (const [id, entry] of this.unsaved) held.set(id, entry.record);
    for (const [id, record] of this.running) held.set(id, record);
    return held;
  }

  /** The last save or read started for a chat, once it has ended. */
  settled(id: string): Promise<void> {
    return this.saves.get(id) ?? Promise.resolve();
  }

  /** The stored record of a chat, read in its turn among that chat's saves. A save that
   *  started before the read has landed when the read runs; a save that starts while the read
   *  is in flight runs after it, and is in `unsaved` for the caller to prefer. A read can
   *  therefore never be left behind by a save, and is not repeated. */
  private read(id: string): Promise<ChatRecord | undefined> {
    const previous = this.saves.get(id) ?? Promise.resolve();
    const read = previous.catch(() => undefined).then(() => this.storage.getChat(id));
    const turn = read.then(() => undefined, () => undefined).finally(() => {
      if (this.saves.get(id) === turn) this.saves.delete(id);
    });
    this.saves.set(id, turn);
    return read;
  }

  /** A save or a rename takes its turn among the chat's operations: it waits for the ones asked
   *  for before it. One asked for while the chat is being deleted is not written; `deletion` is
   *  the deletion that cancelled it, which a rename waits for before it tells the page. */
  private waits(id: string): { cancelled: boolean; deletion: Promise<boolean> | undefined } {
    const wait = { cancelled: this.dead.has(id), deletion: this.deletions.get(id) };
    const waiting = this.waiting.get(id);
    if (waiting === undefined) this.waiting.set(id, [wait]);
    else waiting.push(wait);
    return wait;
  }

  /** A save has ended, written or not: it is no longer one of the chat's saves still to come. */
  private closed(id: string, mine: { record: ChatRecord; wait: { cancelled: boolean } }): void {
    const open = this.openSaves.get(id);
    if (open === undefined) return;
    const index = open.indexOf(mine);
    if (index >= 0) open.splice(index, 1);
    if (open.length === 0) this.openSaves.delete(id);
  }

  /** Save a chat's record. The saves of one chat run one after the other, in the order they
   *  were started. The record is the chat's current one until its save has landed, and stays
   *  so if the save fails; a chat that was deleted is not written back. A save that was asked
   *  for while the chat was being deleted, or that storage had not been given when a delete
   *  was asked for, is not written, whether or not the delete succeeds. */
  save(chat: ChatRecord): Promise<void> {
    const id = chat.id;
    if (this.removed.has(id)) return Promise.resolve();
    const title = this.titles.get(id);
    if (title !== undefined) chat.title = title;
    // The record is held from the moment it is handed over: storage has not been given it yet.
    this.unsaved.set(id, { record: chat, after: this.puts.get(id) ?? 0 });
    this.noteHeld(chat);
    const wait = this.waits(id);
    const mine = { record: chat, wait };
    const open = this.openSaves.get(id);
    if (open === undefined) this.openSaves.set(id, [mine]);
    else open.push(mine);
    const previous = this.saves.get(id) ?? Promise.resolve();
    const save = previous
      .catch(() => undefined)
      .then(() => {
        this.waiting.get(id)?.shift();
        if (wait.cancelled) return 0;
        // What storage is given is the record as it is when this save's turn comes: until then
        // the save will write whatever the record holds by then, and the chat's title is the
        // one a rename gave it last, whatever title the record was handed over with.
        const latest = this.titles.get(id);
        if (latest !== undefined) chat.title = latest;
        const put = (this.puts.get(id) ?? 0) + 1;
        this.puts.set(id, put);
        return this.storage.putChat(chat).then(() => put);
      })
      .then(
        (written) => {
          this.closed(id, mine);
          // A save that was not written wrote nothing, so the record stays held: the delete may
          // still fail, and then this record is the only copy of what it carries.
          if (written === 0) return;
          // The write has landed: the page holds this record no longer — unless it has handed
          // over a newer one since, storage was given this write before the record was handed
          // over, or another save of the record is still to come, which writes it as it is
          // when its turn comes.
          const held = this.unsaved.get(id);
          if (held !== undefined && held.record === chat && written > held.after && !(this.openSaves.get(id) ?? []).some((save) => save.record === chat && !save.wait.cancelled)) this.unsaved.delete(id);
        },
        (err: unknown) => {
          this.closed(id, mine);
          this.notify("Could not save this chat: " + reasonOf(err));
        }
      )
      // Nothing is waiting on this chat's saves any more: the entry is dropped, so that the
      // finished save does not keep the record it wrote alive.
      .finally(() => {
        if (this.saves.get(id) === save) this.saves.delete(id);
      });
    this.saves.set(id, save);
    return save;
  }

  /** A record as the page knows the chat: under the latest title a rename gave it. A rename
   *  that was not written — one a delete cancelled, or one that failed — leaves its title with
   *  the page, and a later save puts it. A record the page holds takes that title itself,
   *  whenever it is shown: it may have been handed over before the rename was asked for, and
   *  kept by an answer that was already under way. A row storage returned is not altered, and
   *  is shown under that title as a copy. */
  private known(record: ChatRecord, page: boolean): ChatRecord {
    const title = this.titles.get(record.id);
    if (title === undefined || title === record.title) return record;
    if (!page) return { ...record, title };
    record.title = title;
    return record;
  }

  /** The chats the list shows: the stored ones, under the latest title a rename gave them, with
   *  a generation's own record and a record whose save has not landed in their place. A record
   *  held when the stored read started stays in the answer even if its save landed and it was
   *  released while the read was in flight, so that a late answer cannot drop a chat that was
   *  there; a chat that is being deleted is left out, whatever the read saw. Every record is
   *  shown under the latest title a rename gave its chat at the time the answer is made, a
   *  rename asked for while the read was in flight included. When the stored chats cannot be
   *  read, only the records this page holds at that moment are listed — the same records
   *  `open` can show without a read — and `stored` says that they are not the stored ones. */
  async list(): Promise<{ chats: ChatRecord[]; stored: boolean }> {
    const held = this.held();
    const seen = new Map(held);
    this.listReads.add(seen);
    let stored: ChatRecord[] = [];
    let readable = true;
    try {
      stored = await this.storage.listChats();
    } catch {
      readable = false;
    }
    const now = this.held();
    const merged = new Map<string, { record: ChatRecord; page: boolean }>();
    if (readable) {
      for (const record of stored) if (!this.dead.has(record.id)) merged.set(record.id, { record, page: false });
      // A record the page held while this read waited has landed in storage, or was saved after
      // the read took its copy; the read may be too old to have it, so it is kept in the answer.
      // This holds for a read that succeeded only: a read that failed says nothing about
      // storage, and a record released before then cannot be opened, so it is not listed.
      for (const [id, record] of seen) if (!this.dead.has(id)) merged.set(id, { record, page: true });
    }
    for (const [id, record] of now) if (!this.dead.has(id)) merged.set(id, { record, page: true });
    this.listReads.delete(seen);
    const chats = [...merged.values()].map(({ record, page }) => this.known(record, page));
    return { chats: chats.sort((a, b) => b.updatedAt - a.updatedAt), stored: readable };
  }

  /** Delete a chat: it takes no new turn and is not written back while the delete is waited
   *  for, and what storage had not been given when the delete was asked for is not written
   *  afterwards either. False, and the chat is whole again, when the delete failed. */
  deleteChat(id: string): Promise<boolean> {
    // A chat whose deletion is under way is being deleted: a second request is that deletion.
    const underWay = this.deletions.get(id);
    if (underWay !== undefined) return underWay;
    const deleting = this.deleted(id).finally(() => {
      if (this.deletions.get(id) === deleting) this.deletions.delete(id);
    });
    this.deletions.set(id, deleting);
    this.dead.mark(id);
    // The turn of a save or a rename that is still waiting may come after the delete has been
    // answered: what storage has not been given by now is not written, whether or not the
    // delete succeeds.
    for (const wait of this.waiting.get(id) ?? []) {
      // The deletion that cancelled a turn is the first one that found it waiting: a later
      // deletion does not take its place, whatever became of the first.
      if (wait.cancelled) continue;
      wait.cancelled = true;
      wait.deletion = deleting;
    }
    return deleting;
  }

  private async deleted(id: string): Promise<boolean> {
    try {
      // A save already under way for this chat ends without writing it back; it is waited for
      // so that it cannot put the chat back after the delete.
      await this.settled(id);
      await this.storage.deleteChat(id);
    } catch (err) {
      this.dead.unmark(id);
      this.notify("Could not delete this chat: " + reasonOf(err));
      return false;
    }
    // The chat is gone from storage: nothing of it is kept in memory, the record of a
    // generation that has not ended yet included. That generation's end is then a no-op.
    this.removed.add(id);
    this.running.delete(id);
    this.unsaved.delete(id);
    this.openSaves.delete(id);
    this.titles.delete(id);
    this.renames.delete(id);
    this.puts.delete(id);
    this.waiting.delete(id);
    this.saves.delete(id);
    return true;
  }

  /** The view has been asked to show a new chat. */
  leave(): void {
    this.navigation += 1;
  }

  /** The record to show for a chat. A chat whose deletion is waiting is not opened, and one
   *  that was marked while the read was in flight is not shown when the read comes back: the
   *  delete waits for this read, and what it is about to delete must not be on screen while it
   *  waits. A choice made while the read was in flight — another chat opened, a new chat — is
   *  the one that stands; this read is not allowed to replace it. The generation's own record,
   *  or a record whose save has not landed, is ahead of the stored one: it holds the reply so
   *  far. Whichever is shown is shown under the latest title a rename gave the chat at the time
   *  the answer is made, a rename asked for while the read was in flight included. */
  async open(id: string): Promise<Opened> {
    if (this.dead.has(id)) return { kind: "ignored" };
    this.navigation += 1;
    const navigation = this.navigation;
    let record: ChatRecord | undefined;
    try {
      record = await this.read(id);
    } catch (err) {
      if (navigation !== this.navigation || this.dead.has(id)) return { kind: "ignored" };
      // The stored copy could not be read. If this page still holds the chat — a generation's
      // own record, or one whose save failed — that record is what is shown; otherwise the
      // current view stays, for the read failed and not the chat.
      const live = this.heldRecord(id);
      if (live === undefined) return { kind: "unreadable", notice: "Could not open this chat: " + reasonOf(err) };
      return {
        kind: "show",
        record: this.known(live, true),
        notice: "The saved copy of this chat could not be read; showing what this page still holds.",
      };
    }
    if (navigation !== this.navigation || this.dead.has(id)) return { kind: "ignored" };
    const live = this.heldRecord(id);
    if (live !== undefined) return { kind: "show", record: this.known(live, true), notice: null };
    return { kind: "show", record: record === undefined ? null : this.known(record, false), notice: null };
  }

  /** Rename the chat's current record — the generation's own copy, a copy whose save has not
   *  landed, and the stored one — and nothing else. The stored record is read and written in
   *  one transaction, in the chat's turn among its saves and reads, so a reply saved just
   *  before or just after the rename is not replaced by the older list of messages the row was
   *  drawn from, and a rename that was asked for before a delete has ended when the delete is
   *  made. A chat that is being deleted is not written back, and neither is a rename that was
   *  asked for while it was, or that storage had not been given when a delete was asked for: a
   *  rename that was not written leaves its title with the page, which the list and an opened
   *  chat show, and a later save puts it. The page is told when a rename is not written because
   *  the chat was being deleted, once the delete that cancelled it has ended and the chat is
   *  still there: storage has not been given the title. A rename whose title a later rename has
   *  replaced before its turn comes is not written either — the title that is written is the
   *  latest one, and it is written once — and a rename of a chat that storage has no copy of is
   *  not written, and the page is told so. */
  rename(id: string, title: string): Promise<void> {
    this.titles.set(id, title);
    const number = (this.renames.get(id) ?? 0) + 1;
    this.renames.set(id, number);
    const running = this.running.get(id);
    if (running !== undefined) running.title = title;
    const live = this.unsaved.get(id)?.record;
    if (live !== undefined) live.title = title;
    const wait = this.waits(id);
    const previous = this.saves.get(id) ?? Promise.resolve();
    const turn = previous
      .catch(() => undefined)
      .then(() => {
        this.waiting.get(id)?.shift();
        if (wait.cancelled) return "cancelled";
        if (this.renames.get(id) !== number) return "replaced";
        return this.storage
          .updateChat(id, (stored) => ({ ...stored, title }))
          .then((row) => (row === undefined ? "missing" : "written"));
      })
      .then(
        (outcome) => {
          // Storage has no copy of the chat: the title was not written, and the page keeps it
          // until the chat is saved again.
          if (outcome === "missing") {
            this.notify(
              "Could not rename this chat: storage has no copy of it. The new title is kept on this page until the chat is saved again."
            );
          }
        },
        (err: unknown) => {
          this.notify("Could not rename this chat: " + reasonOf(err));
        }
      )
      .finally(() => {
        if (this.saves.get(id) === turn) this.saves.delete(id);
      });
    this.saves.set(id, turn);
    return turn.then(() => {
      if (!wait.cancelled) return undefined;
      // The page shows this title, and storage has not been given it. The delete that cancelled
      // this rename decides whether the chat is still there: the page is told once that delete
      // has ended, and only if the chat is. A chat that is gone is another matter: there is
      // nothing left to tell it about. The chat's later turns do not wait for this.
      return (wait.deletion ?? Promise.resolve()).then(() => {
        if (!this.removed.has(id)) {
          this.notify(
            "Could not rename this chat: it was being deleted, so the new title was not saved. It is kept on this page until the chat is saved again."
          );
        }
      });
    });
  }
}
