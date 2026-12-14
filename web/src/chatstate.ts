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
  /** The latest record of every chat whose last save has not been confirmed: a generation's
   *  own record, and a record whose save failed or was skipped. Such a record is what the list
   *  and a reopened chat show; once its save has landed, the stored one is used again. */
  private readonly unsaved = new Map<string, { record: ChatRecord; version: number }>();
  /** How many saves have been started for a chat, and the last of them. */
  private readonly saveVersions = new Map<string, number>();
  /** The newest save started for a chat, the record it was started for, and whether storage has
   *  been given it yet. */
  private readonly lastSave = new Map<string, { record: ChatRecord; made: boolean }>();
  /** The saves and renames of each chat whose turn has not come yet, in the order they were
   *  asked for. */
  private readonly waiting = new Map<string, { cancelled: boolean }[]>();
  private readonly saves = new Map<string, Promise<void>>();
  /** The latest title a rename gave a chat: a save that was already under way must not put
   *  the older one back. Kept for the life of the page: a title is a few characters, and a
   *  save started later must still put the newest one. */
  private readonly titles = new Map<string, string>();
  /** The record of every chat that is generating. */
  private readonly running = new Map<string, ChatRecord>();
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

  /** A generation has taken a chat as its own record: the page holds that record from now on.
   *  A chat whose deletion is waiting, or is done, takes no new generation: nothing of it is
   *  held from then on. */
  runStarted(chat: ChatRecord): void {
    if (this.isDead(chat.id)) return;
    this.running.set(chat.id, chat);
  }

  /** A generation has ended. Its record is still the page's while a save of it has not landed.
   *  A generation that ends without a save of its record leaves it with the page: only a save
   *  asked for after the end writes what the record holds then — unless the newest save asked
   *  for before the end was started for this very record and has not been given to storage yet,
   *  for that one writes the record as it is when the generation ends. A chat whose deletion is
   *  waiting keeps its record the same way — the delete may fail, and the chat is then whole
   *  again with a reply that was never saved — and a chat that is gone holds nothing. */
  runEnded(chat: ChatRecord): void {
    const id = chat.id;
    if (this.running.get(id) !== chat) return;
    this.running.delete(id);
    if (this.removed.has(id)) return;
    const last = this.lastSave.get(id);
    if (last !== undefined && !last.made && last.record === chat) return;
    // No save has this version, so a save asked for before the end that lands does not release
    // the record: it carries what the record was when storage was given it.
    this.unsaved.set(id, { record: chat, version: 0 });
  }

  /** The record this page holds ahead of storage for a chat: a generation's own record, or a
   *  record whose last save has not landed. */
  heldRecord(id: string): ChatRecord | undefined {
    return this.running.get(id) ?? this.unsaved.get(id)?.record;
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
   *  for before it. One asked for while the chat is being deleted is not written. */
  private waits(id: string): { cancelled: boolean } {
    const wait = { cancelled: this.dead.has(id) };
    const waiting = this.waiting.get(id);
    if (waiting === undefined) this.waiting.set(id, [wait]);
    else waiting.push(wait);
    return wait;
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
    const version = (this.saveVersions.get(id) ?? 0) + 1;
    this.saveVersions.set(id, version);
    this.unsaved.set(id, { record: chat, version });
    // What storage is given is the record as it is when this save's turn comes: until then
    // the save will write whatever the record holds by then.
    const last = { record: chat, made: false };
    this.lastSave.set(id, last);
    const wait = this.waits(id);
    const previous = this.saves.get(id) ?? Promise.resolve();
    const save = previous
      .catch(() => undefined)
      .then(() => {
        this.waiting.get(id)?.shift();
        if (wait.cancelled) return false;
        last.made = true;
        return this.storage.putChat(chat).then(() => true);
      })
      .then(
        (written) => {
          // A save that was skipped wrote nothing, so the record stays held: the delete may
          // still fail, and then this record is the only copy of what it carries.
          if (written && this.unsaved.get(id)?.version === version) this.unsaved.delete(id);
        },
        (err: unknown) => {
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

  /** The chats the list shows: the stored ones, with a generation's own record and a record
   *  whose save has not landed in their place. A record held when the stored read started stays
   *  in the answer even if its save landed and it was released while the read was in flight,
   *  so that a late answer cannot drop a chat that was there; a chat that is being deleted is
   *  left out, whatever the read saw. When the stored chats cannot be read, only the records
   *  this page holds at that moment are listed — the same records `open` can show without a
   *  read — and `stored` says that they are not the stored ones. */
  async list(): Promise<{ chats: ChatRecord[]; stored: boolean }> {
    const held = this.held();
    let stored: ChatRecord[] = [];
    let readable = true;
    try {
      stored = await this.storage.listChats();
    } catch {
      readable = false;
    }
    const merged = new Map<string, ChatRecord>();
    if (readable) {
      for (const record of stored) if (!this.dead.has(record.id)) merged.set(record.id, record);
      // A record released while the read was in flight has landed in storage; the read may be
      // too old to have it, so it is kept in the answer. This holds for a read that succeeded
      // only: a read that failed says nothing about storage, and a record that has been
      // released cannot be opened, so it is not listed.
      for (const [id, record] of held) if (!this.dead.has(id)) merged.set(id, record);
    }
    for (const [id, record] of this.held()) if (!this.dead.has(id)) merged.set(id, record);
    return { chats: [...merged.values()].sort((a, b) => b.updatedAt - a.updatedAt), stored: readable };
  }

  /** Delete a chat: it takes no new turn and is not written back while the delete is waited
   *  for, and what storage had not been given when the delete was asked for is not written
   *  afterwards either. False, and the chat is whole again, when the delete failed. */
  async deleteChat(id: string): Promise<boolean> {
    this.dead.mark(id);
    // The turn of a save or a rename that is still waiting may come after the delete has been
    // answered: what storage has not been given by now is not written, whether or not the
    // delete succeeds.
    for (const wait of this.waiting.get(id) ?? []) wait.cancelled = true;
    try {
      // A save already under way for this chat ends without writing it back; it is waited for
      // so that it cannot put the chat back after the delete.
      await this.settled(id);
      await this.storage.deleteChat(id);
    } catch (err) {
      this.dead.unmark(id);
      // The delete failed, so the chat is whole again: save the record it held while the
      // delete was under way, so an interrupted reply is not left only in this page.
      const held = this.unsaved.get(id);
      if (held !== undefined) void this.save(held.record);
      this.notify("Could not delete this chat: " + reasonOf(err));
      return false;
    }
    // The chat is gone from storage: nothing of it is kept in memory, the record of a
    // generation that has not ended yet included. That generation's end is then a no-op.
    this.removed.add(id);
    this.running.delete(id);
    this.unsaved.delete(id);
    this.titles.delete(id);
    this.saveVersions.delete(id);
    this.lastSave.delete(id);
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
   *  far. */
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
        record: live,
        notice: "The saved copy of this chat could not be read; showing what this page still holds.",
      };
    }
    if (navigation !== this.navigation || this.dead.has(id)) return { kind: "ignored" };
    return { kind: "show", record: this.heldRecord(id) ?? record ?? null, notice: null };
  }

  /** Rename the chat's current record — the generation's own copy, a copy whose save has not
   *  landed, and the stored one — and nothing else. The stored record is read and written in
   *  one transaction, in the chat's turn among its saves and reads, so a reply saved just
   *  before or just after the rename is not replaced by the older list of messages the row was
   *  drawn from, and a rename that was asked for before a delete has ended when the delete is
   *  made. A chat that is being deleted is not written back, and neither is a rename that was
   *  asked for while it was, or that storage had not been given when a delete was asked for. */
  rename(id: string, title: string): Promise<void> {
    this.titles.set(id, title);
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
        if (wait.cancelled) return undefined;
        return this.storage.updateChat(id, (stored) => ({ ...stored, title }));
      })
      .then(
        () => undefined,
        (err: unknown) => {
          this.notify("Could not rename this chat: " + reasonOf(err));
        }
      )
      .finally(() => {
        if (this.saves.get(id) === turn) this.saves.delete(id);
      });
    this.saves.set(id, turn);
    return turn;
  }
}
