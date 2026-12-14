/**
 * What the About panel's key field, and the auth bar, say of the key the tab keeps: only what
 * a fresh read of the tab's session storage is known to show. No storage and no page here, so
 * that both controls say the same thing for the same state.
 */

/** What the tab's session storage is known to hold of a key that is asked about. */
export type KeyHeld = "same" | "other" | "none" | "unknown";

// The note under the key field says what is known of the key's keeping, and no more: what the
// tab's session storage is known to hold, as a fresh read of it shows. What a reload has is
// what that storage holds then, if the page can read it then: no note says that the slot will
// hold then what it holds now.
export const keyNoteFor = (known: "key" | "none" | "unknown"): string =>
  known === "key"
    ? "The tab's session storage holds a key now. A reload has it again only if that storage still holds it then and can be read then. The browser clears it when the tab's session ends. Select Forget to remove it now."
    : known === "none"
      ? "No key is kept for this tab's session."
      : "This page cannot say whether the browser keeps a key for this tab. A reload has one again only if the browser's session storage holds one then and can be read then. Select Forget to remove it now.";

/** What a Save or a Forget of a key did, as a fresh read of the tab's storage shows it now:
 *  `held` is what that storage is known to hold of the key that was set, or of any key after
 *  a removal. What a reload has is what that storage holds then, if the page can read it
 *  then: no notice says that the slot will hold then what it holds now. Nothing is said of
 *  what a reload will ask for: that is for the server to decide when it answers the requests
 *  the page makes. */
export const keyOutcomeFor = (kind: "set" | "removed", held: KeyHeld): string => {
  if (kind === "removed") {
    return held === "none"
      ? "Key removed."
      : held === "unknown"
        ? "Key removed from this page. Whether this browser has removed the copy it keeps for the tab could not be confirmed. Close the tab to be sure it is gone."
        : "Key removed from this page. This browser still keeps a key for this tab. A reload has it again only if that storage still holds it then and can be read then, and requests are sent with the key the page finds. Close the tab to be sure it is gone.";
  }
  return held === "same"
    ? "Key set for this tab. A reload has it again only if the browser's session storage still holds it then and can be read then."
    : held === "other"
      ? "Key set for this page. This browser keeps another key for this tab, not the one set here. A reload has that other key again only if the storage still holds it then and can be read then, and requests are sent with the key the page finds."
      : held === "none"
        ? "Key set for this page. This browser keeps no key for this tab: a reload has no key of its own to send unless that storage holds one then and can be read then."
        : "Key set for this page. Whether this browser keeps it for the tab could not be confirmed. A reload has a key only if the browser's session storage holds one then and can be read then.";
};
