// The menu bar at the top of the editor: File, Edit, View, Help, as in
// any desktop program. Every entry is a command (commands.js), named by
// its id: the menu shows its label, keys, whether it is checked and can
// run, and runs it, as its button and keys do.
//
// Click a menu to open it; while one is open, pointing at another opens
// that one; a click elsewhere, Escape or choosing an entry closes it.
// The arrow keys move between entries.
//
// Other modules add entries: the page in a browser (host.js) puts what
// to do with the project, kept in the browser or in a folder, into File.
//
//   addMenuItems("File", ["project.import", null], { first: true });
//
// An entry is a command's id; null is a separator.

import { command, enabled, runCommand } from "./commands.js";

const MENUS = ["File", "Edit", "View", "Help"];
const entries = new Map(MENUS.map((name) => [name, []]));
let bar = null;
let open = null; // { name, list }

/** Add `items` (commands' ids) to menu `name` (at its end, or with `first` before the rest). */
export function addMenuItems(name, items, { first = false } = {}) {
  const list = entries.get(name);
  if (first) list.unshift(...items);
  else list.push(...items);
}

/** Build the bar after the title; the toolbar stays as it is. */
export function startMenuBar() {
  addMenuItems("File", ["file.render", "file.cancel-render", "file.settings"]); // a command not defined in this page is left out
  addMenuItems("Edit", ["edit.undo", "edit.redo", null, "edit.cut", "edit.copy", "edit.paste", "edit.duplicate", "edit.split"]);
  addMenuItems("View", ["view.thumbnails", "view.indices", "view.teleprompter", "view.subtitles"]);
  addMenuItems("Help", ["help.keys"]);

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
  for (const id of entries.get(name)) {
    const item = id === null ? null : command(id);
    if (id === null) {
      list.append(document.createElement("hr"));
      continue;
    }
    if (!item) continue; // not defined in this page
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
    keys.textContent = item.keys?.[0] ?? "";
    entry.append(mark, label, keys);
    if (item.checked) entry.setAttribute("aria-checked", String(item.checked()));
    entry.disabled = !enabled(id);
    entry.addEventListener("click", () => {
      close();
      runCommand(id);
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
