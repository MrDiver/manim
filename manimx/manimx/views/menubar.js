// The menu bar at the top of the editor: File, Edit, View, Help, as in
// any desktop program. Every entry does what a button or key of the page
// does already; the menus make them findable.
//
// Click a menu to open it; while one is open, pointing at another opens
// that one; a click elsewhere, Escape or choosing an entry closes it.
// The arrow keys move between entries.
//
// Other modules add entries: the page in a browser (host.js) puts what
// to do with the project, kept in the browser or in a folder, into File.
//
//   addMenuItems("File", [{ label: "Import a ZIP…", action: () => ... }, null], { first: true });
//
// An entry: { label, action, keys?, checked?: () => bool, enabled?: () => bool };
// null is a separator.

const MENUS = ["File", "Edit", "View", "Help"];
const entries = new Map(MENUS.map((name) => [name, []]));
let bar = null;
let open = null; // { name, list }

let renderHere = null; // where the page renders itself (export.js): what Render does

/** Make File → Render… call `render` (a page that renders in itself). */
export function setRenderAction(render) {
  renderHere = render;
}

/** Add `items` to menu `name` (at its end, or with `first` before the rest). */
export function addMenuItems(name, items, { first = false } = {}) {
  const list = entries.get(name);
  if (first) list.unshift(...items);
  else list.push(...items);
}

/** A click on the button with id `id` (the toolbar's own), if it is shown. */
const click = (id) => () => document.getElementById(id)?.click();
const shown = (id) => () => {
  const element = document.getElementById(id);
  return Boolean(element) && !element.hidden && !element.disabled;
};
const pressed = (id) => () => document.getElementById(id)?.getAttribute("aria-pressed") === "true";

/** Build the bar after the title; the toolbar stays as it is. */
export function startMenuBar() {
  addMenuItems("File", [
    { label: "Render…", action: () => (renderHere ? renderHere() : click("render-button")()), enabled: () => renderHere !== null || shown("render-button")() },
    { label: "Settings…", action: click("settings-button"), enabled: shown("settings-button") },
  ]);
  addMenuItems("Edit", [
    { label: "Undo", keys: "Ctrl+Z", action: click("undo"), enabled: shown("undo") },
    { label: "Redo", keys: "Ctrl+Shift+Z", action: click("redo"), enabled: shown("redo") },
  ]);
  addMenuItems("View", [
    { label: "Thumbnails", action: click("thumbs-toggle"), checked: pressed("thumbs-toggle") },
    { label: "Indices", action: click("indices"), checked: pressed("indices") },
    { label: "Teleprompter", keys: "T", action: click("prompter-button"), checked: pressed("prompter-button") },
    { label: "Subtitles", keys: "C", action: click("captions"), checked: pressed("captions") },
  ]);
  addMenuItems("Help", [{ label: "Keys and mouse", keys: "?", action: click("help-button") }]);

  bar = document.createElement("nav");
  bar.className = "menubar";
  bar.setAttribute("role", "menubar");
  for (const name of MENUS) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = name;
    button.setAttribute("role", "menuitem");
    button.setAttribute("aria-haspopup", "menu");
    button.addEventListener("click", () => (open?.name === name ? close() : show(name, button)));
    button.addEventListener("pointerenter", () => {
      if (open && open.name !== name) show(name, button);
    });
    bar.append(button);
  }
  document.getElementById("title").after(bar);
  addEventListener("pointerdown", (event) => {
    if (open && !open.list.contains(event.target) && !bar.contains(event.target)) close();
  });
  addEventListener("keydown", (event) => {
    if (!open) return;
    if (event.key === "Escape") close();
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const buttons = [...open.list.querySelectorAll("button:not(:disabled)")];
      const at = buttons.indexOf(document.activeElement);
      const next = event.key === "ArrowDown" ? at + 1 : at - 1;
      buttons[(next + buttons.length) % buttons.length]?.focus();
    }
  });
}

function show(name, button) {
  close();
  const list = document.createElement("div");
  list.className = "context-menu menubar-list";
  list.setAttribute("role", "menu");
  for (const item of entries.get(name)) {
    if (item === null) {
      list.append(document.createElement("hr"));
      continue;
    }
    const entry = document.createElement("button");
    entry.type = "button";
    entry.setAttribute("role", item.checked ? "menuitemcheckbox" : "menuitem");
    const mark = document.createElement("span");
    mark.className = "menubar-check";
    mark.textContent = item.checked?.() ? "✓" : "";
    const label = document.createElement("span");
    label.textContent = item.label;
    const keys = document.createElement("span");
    keys.className = "menubar-keys";
    keys.textContent = item.keys ?? "";
    entry.append(mark, label, keys);
    if (item.checked) entry.setAttribute("aria-checked", String(item.checked()));
    entry.disabled = item.enabled ? !item.enabled() : false;
    entry.addEventListener("click", () => {
      close();
      item.action();
    });
    list.append(entry);
  }
  document.body.append(list);
  const box = button.getBoundingClientRect();
  list.style.left = `${box.left}px`;
  list.style.top = `${box.bottom + 2}px`;
  button.setAttribute("aria-expanded", "true");
  open = { name, list, button };
}

function close() {
  if (!open) return;
  open.list.remove();
  open.button.setAttribute("aria-expanded", "false");
  open = null;
}
