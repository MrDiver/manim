// What the editor can be told to do, each once: the commands. A command
// is an object, defined by the module that owns what it does, and every
// way to give it goes through it:
//
//   defineCommand({ id: "undo", label: "Undo", keys: ["Ctrl+Z"], run, enabled });
//   bindButton(element, "undo");          // a toolbar button runs it
//   menu entries name it by id (menubar.js)
//   its keys run it: one key listener for the page (here)
//
// A command: { id, label, keys?: [key, …], run(), enabled?(): bool,
// checked?(): bool }. A key is written as the menus show it: "Ctrl+Z",
// "Ctrl+Shift+Z", "Shift+ArrowLeft", "T", "?", "Space" (Ctrl is also ⌘).
// Keys do nothing while typing (an input, a text area, a dialog), nor for
// a command that is not enabled. Several commands may share a key where
// at most one is enabled at a time (Delete removes the selected clips or
// the selected sounds) or all should run (Escape).
//
// A host has its own way of doing some commands (host.js: the page alone
// renders the video itself, `manimx ui` in a process): hostCommand(id,
// changes) replaces those parts of the command, whenever it is defined.

const commands = new Map(); // id: command
const hosted = new Map(); // id: what the host does differently

/** Define a command (see the module docs); a host's changes apply over it. */
export function defineCommand(command) {
  commands.set(command.id, { ...command, ...hosted.get(command.id) });
}

/** The host's own way of doing command `id`: `changes` over its definition. */
export function hostCommand(id, changes) {
  hosted.set(id, { ...hosted.get(id), ...changes });
  if (commands.has(id)) commands.set(id, { ...commands.get(id), ...changes });
}

/** The command with `id`, or undefined. */
export function command(id) {
  return commands.get(id);
}

/** Whether command `id` can run now. */
export function enabled(id) {
  const found = commands.get(id);
  return Boolean(found) && (found.enabled ? found.enabled() : true);
}

/** Run command `id` if it can run now; whether it ran. */
export function runCommand(id) {
  if (!enabled(id)) return false;
  commands.get(id).run();
  return true;
}

/** A click on `element` runs command `id`. */
export function bindButton(element, id) {
  element?.addEventListener("click", () => runCommand(id));
}

/** The key `event` stands for, written as commands name keys. */
export function keyOf(event) {
  let key = event.key === " " ? "Space" : event.key;
  if (key.length === 1) key = key.toUpperCase();
  // A typed character already holds its Shift ("?", "+"); a letter or a named key does not.
  const shift = event.shiftKey && (key.length > 1 || /[A-Z]/.test(key));
  return [event.ctrlKey || event.metaKey ? "Ctrl" : null, event.altKey ? "Alt" : null, shift ? "Shift" : null, key].filter(Boolean).join("+");
}

addEventListener("keydown", (event) => {
  if (event.defaultPrevented || event.target.closest?.("input, select, textarea, dialog, [contenteditable]")) return;
  const key = keyOf(event);
  const matching = [...commands.values()].filter((item) => item.keys?.includes(key) && enabled(item.id));
  if (!matching.length) return;
  event.preventDefault(); // not the browser's (Ctrl+D is its bookmark)
  for (const item of matching) item.run();
});
