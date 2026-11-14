// The right-click menu of the editor (ADR-0004): what can be done to the
// thing clicked, in plain words. Each part of the page builds its own
// items and calls showMenu; one menu is open at a time, and a click
// elsewhere, Escape or the mouse wheel closes it.
//
//   showMenu(event, [
//     { label: "Record", action: () => ... },
//     { label: "Use audio words", action: ..., disabled: true, hint: "why" },
//     null,                                    // a separator
//   ]);

let open = null; // the menu element shown

export function showMenu(event, items) {
  event.preventDefault();
  event.stopPropagation();
  closeMenu();
  const menu = document.createElement("div");
  menu.className = "context-menu";
  menu.setAttribute("role", "menu");
  for (const item of items) {
    if (item === null) {
      const line = document.createElement("hr");
      menu.append(line);
      continue;
    }
    const entry = document.createElement("button");
    entry.type = "button";
    entry.setAttribute("role", "menuitem");
    entry.textContent = item.label;
    if (item.hint) entry.title = item.hint;
    entry.disabled = Boolean(item.disabled);
    entry.addEventListener("click", () => {
      closeMenu();
      item.action();
    });
    menu.append(entry);
  }
  document.body.append(menu);
  // Inside the window: flipped to the left or up where it would not fit.
  const { innerWidth, innerHeight } = window;
  const box = menu.getBoundingClientRect();
  menu.style.left = `${Math.min(event.clientX, innerWidth - box.width - 4)}px`;
  menu.style.top = `${Math.min(event.clientY, innerHeight - box.height - 4)}px`;
  menu.querySelector("button:not(:disabled)")?.focus();
  open = menu;
}

export function closeMenu() {
  open?.remove();
  open = null;
}

addEventListener("pointerdown", (event) => {
  if (open && !open.contains(event.target)) closeMenu();
});
addEventListener("keydown", (event) => {
  if (event.key === "Escape") closeMenu();
});
addEventListener("blur", closeMenu);
// Scrolling by hand closes it (a wheel); a redraw restoring the timeline's scroll does not.
addEventListener("wheel", closeMenu, { passive: true });
