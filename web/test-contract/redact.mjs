// Removes one secret from anything that is about to be printed or recorded. A server's own
// answers are printed and recorded too, and a faulty server could put the key in one of them.

// What stands in for the key must not hold the key itself: a key can be as short as a letter,
// and the usual "[redacted]" holds an "a". A stand-in is taken that shares no character with
// the key, or with the key as JSON writes it, so that nothing printed or recorded can hold the
// key, not even across the edges of a replacement.
const STAND_INS = ["[redacted]", "[removed]", "[hidden]", "[masked]", "[secret]", "[omitted]", "[withheld]", "[blank]", "[gone]", "[...]", "***", "###", "~~~", "---", "___"];
const PRINTABLE = Array.from({ length: 95 }, (_, at) => String.fromCharCode(32 + at));

export const redactWith = (secret) => {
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
    // match could then join the text on either side into the key again: such a line is dropped.
    return forms.some((form) => out.includes(form)) ? "" : out;
  };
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
