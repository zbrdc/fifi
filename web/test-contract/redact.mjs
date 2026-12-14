// Removes one secret from anything that is about to be printed or recorded. A server's own
// answers are printed and recorded too, and a faulty server could put the key in one of them.
export const redactWith = (secret) => {
  const clean = (text) => (secret === "" ? text : text.split(secret).join("[redacted]"));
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
