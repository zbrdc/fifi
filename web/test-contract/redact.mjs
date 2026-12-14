// Removes one secret from anything that is about to be printed or recorded. A server's own
// answers are printed and recorded too, and a faulty server could put the key in one of them.

// What stands in for the key must not hold the key itself: a key can be as short as a letter,
// and the usual "[redacted]" holds an "a". A stand-in is taken that shares no character with
// the key, or with the key as JSON writes it, so that nothing printed or recorded can hold the
// key, not even across the edges of a replacement.
const STAND_INS = ["[redacted]", "[removed]", "[hidden]", "[masked]", "[secret]", "[omitted]", "[withheld]", "[blank]", "[gone]", "[...]", "***", "###", "~~~", "---", "___"];
const PRINTABLE = Array.from({ length: 95 }, (_, at) => String.fromCharCode(32 + at));

const removal = (secret) => {
  // The key as it stands, and as JSON writes it: a key with a quote, a backslash or a control
  // character in it is escaped wherever it is held as JSON. The longer form goes first.
  const forms = secret === "" ? [] : [...new Set([secret, JSON.stringify(secret).slice(1, -1)])].sort((a, b) => b.length - a.length);
  const letters = new Set(forms.join(""));
  const spare = (text) => [...text].every((letter) => !letters.has(letter));
  // A key that holds every printable character leaves no printable stand-in; one is then taken
  // from beyond them.
  const beyond = () => {
    for (let point = 0x2022; point <= 0x10ffff; point += 1) {
      if (point >= 0xd800 && point <= 0xdfff) continue;
      const letter = String.fromCodePoint(point);
      if (spare(letter)) return letter;
    }
    return "";
  };
  const standIn = STAND_INS.find(spare) ?? (PRINTABLE.filter(spare).slice(0, 9).join("") || beyond());
  const clean = (text) => {
    const out = forms.reduce((joined, form) => joined.split(form).join(standIn), text);
    // Nothing is left to stand in for a key that holds every character there is. Removing a
    // match could then join the text on either side into the key again: such a text is dropped.
    return forms.some((form) => out.includes(form)) ? "" : out;
  };
  return { forms, standIn, clean };
};

export const redactWith = (secret) => {
  const { clean } = removal(secret);
  const walk = (value) => {
    if (typeof value === "string") return clean(value);
    if (Array.isArray(value)) return value.map(walk);
    if (value !== null && typeof value === "object") {
      return Object.fromEntries(Object.entries(value).map(([name, item]) => [clean(name), walk(item)]));
    }
    return value;
  };
  return walk;
};

/** Removes the key from a line that is about to be printed to a stream and returns it with its
 *  ending: the ending is part of what is printed, and a key can hold one. What was printed
 *  before must not join with what is printed now into the key either. A reader may be given one
 *  stream at a time; both streams as one, in the order they were printed; or one whole stream
 *  followed by the other, in either order — which is what a caller that captures the two streams
 *  separately and joins them gets, whichever of the two was printed first. So of each stream the
 *  end of what it has been given is kept, as far back as a key could reach into it, and so is
 *  its start; and so is the end of what was printed whichever stream it went to. A line that
 *  would complete a key with any of those is set apart by the stand-in, which shares no
 *  character with the key: at its start, where it meets what was printed before, or at the very
 *  end of the stream, after the line's ending, where its stream is followed by the other one. A
 *  unit that would still hold the key is not printed at all. */
export const redactLineWith = (secret) => {
  const { forms, standIn, clean } = removal(secret);
  const reach = Math.max(0, ...forms.map((form) => form.length)) - 1;
  // A key of one character cannot be put together from two lines, so nothing is kept then.
  const end = (kept, unit) => (reach > 0 ? (kept + unit).slice(-reach) : "");
  const start = (kept, unit) => (reach > 0 ? (kept + unit).slice(0, reach) : "");
  const holds = (text) => forms.some((form) => text.includes(form));
  // Whether the last place the key is found in a text runs past a boundary in it.
  const runsPast = (text, boundary) => forms.some((form) => { const at = text.lastIndexOf(form); return at !== -1 && at + form.length > boundary; });
  let printed = "";
  const streams = { stdout: { end: "", start: "", length: 0 }, stderr: { end: "", start: "", length: 0 } };
  const printer = (name) => (text) => {
    const here = streams[name];
    const there = streams[name === "stdout" ? "stderr" : "stdout"];
    let unit = clean(text + "\n");
    if (reach > 0) {
      // What the line follows: both streams as one, in the order they were printed; this stream
      // alone; the other stream whole and then this one — where the key may also have begun in
      // an earlier line of this stream, when that is all of it so far.
      const follows = [printed + unit, here.end + unit, there.end + unit];
      if (here.length <= reach) {
        const before = there.end + here.end;
        if (runsPast(before + unit, before.length)) follows.push(before + unit);
      }
      if (follows.some(holds)) unit = standIn === "" ? "" : standIn + unit;
      if (unit !== "") {
        // What the line is followed by: this stream whole, and then the start of the other one.
        const before = here.end + unit;
        if (runsPast(before + there.start, before.length)) {
          // The stand-in goes at the very end of what this stream has been given, after the
          // line's ending: a key can begin with that ending, and a stand-in set before it would
          // leave the key whole.
          unit = standIn === "" ? "" : unit + standIn;
        }
      }
    }
    printed = end(printed, unit);
    here.end = end(here.end, unit);
    here.start = start(here.start, unit);
    here.length += unit.length;
    return unit;
  };
  return { stdout: printer("stdout"), stderr: printer("stderr") };
};
