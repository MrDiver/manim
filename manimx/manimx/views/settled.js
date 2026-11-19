// Waiting until the page is settled: until fields of its shared state
// (app.js `state`) are false, such as `playing` and `dragging`. Thumbnails
// wait to draw until nothing plays or is dragged; a changed timeline
// waits to load until no clip is dragged.
//
//   await settled(state, "playing", "dragging");
//
// The modules that set those fields go on assigning them
// (`state.dragging = true`); a watched field tells its waiters when it
// changes, so nobody looks again and again.

const watched = new WeakMap(); // state: Map(field: Set of waiters)

/** Resolves once every one of `fields` of `state` is false (at once if they are). */
export function settled(state, ...fields) {
  const ready = () => fields.every((field) => !state[field]);
  if (ready()) return Promise.resolve();
  return new Promise((resolve) => {
    const waiter = () => {
      if (!ready()) return;
      for (const field of fields) waitersOf(state, field).delete(waiter);
      resolve();
    };
    for (const field of fields) waitersOf(state, field).add(waiter);
  });
}

/** The waiters of `field`, which is watched from its first waiter on. */
function waitersOf(state, field) {
  if (!watched.has(state)) watched.set(state, new Map());
  const fields = watched.get(state);
  if (!fields.has(field)) {
    const waiters = new Set();
    fields.set(field, waiters);
    let value = state[field];
    Object.defineProperty(state, field, {
      configurable: true,
      enumerable: true,
      get: () => value,
      set: (next) => {
        value = next;
        if (!next) for (const waiter of [...waiters]) waiter();
      },
    });
  }
  return fields.get(field);
}
