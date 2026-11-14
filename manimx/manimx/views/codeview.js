// The Code tab: the project's scene code, scene documents, scripts and
// manimx.json, edited in the page (Monaco, from a CDN; a plain text box
// if it does not load).
//
// The files come from the editor's API (apps/editor/api.py: /api/files,
// /api/file), so the tab works the same with `manimx ui` (the server
// writes the file and its watcher reloads) and in the page alone (Python
// in Pyodide writes it and reloads at once; host.js keeps the store).
// Ctrl+S or Save writes the file; a file with unsaved changes has a dot.
// A scene that fails shows its error above the frame, as when saved in
// any other editor.

const MONACO = "https://cdn.jsdelivr.net/npm/monaco-editor@0.52.2/min/vs";
const LANGUAGES = { ".py": "python", ".json": "json", ".md": "markdown", ".toml": "ini", ".txt": "plaintext" };

const elements = {
  view: document.getElementById("code-view"),
};
let editor = null; // { get(), set(text, language), focus() }
let files = []; // paths, from /api/files
let current = null; // the path shown
let saved = ""; // its text as last saved or loaded
let list = null /* the explorer */, status = null, saveButton = null;

/** Called when the Code tab is shown. */
export async function showCode() {
  if (!editor) await build();
  await refreshFiles();
  if (current === null && files.length) await open(files.find((name) => name.endsWith(".py") && name.startsWith("scenes/") && !name.endsWith("__init__.py")) ?? files[0]);
  editor.focus();
}

async function build() {
  elements.view.innerHTML = "";
  const head = document.createElement("div");
  head.className = "code-head";
  const title = document.createElement("span");
  title.className = "code-title";
  saveButton = document.createElement("button");
  saveButton.type = "button";
  saveButton.textContent = "Save";
  saveButton.title = "Save the file (Ctrl+S): the preview shows it at once";
  saveButton.addEventListener("click", save);
  status = document.createElement("span");
  status.className = "code-status";
  head.append(title, saveButton, status);
  list = document.createElement("nav");
  list.className = "code-files";
  list.title = "The project's files";
  const body = document.createElement("div");
  body.className = "code-body";
  const area = document.createElement("div");
  area.className = "code-editor";
  const side = document.createElement("div");
  side.className = "code-side";
  const tools = document.createElement("div");
  tools.className = "code-tools";
  tools.append(
    tool("+ File", "A new file (scenes/name.py, notes.md, ...)", newFile),
    tool("Rename", "Rename or move the open file", renameFile),
    tool("Delete", "Delete the open file", deleteFile),
  );
  side.append(tools, list);
  body.append(side, area);
  elements.view.append(head, body);
  titleElement = title;
  editor = await monacoIn(area) ?? textAreaIn(area);
  elements.view.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "s") {
      event.preventDefault();
      save();
    }
    event.stopPropagation(); // the timeline's keys (Space, S, Delete) are not for the code
  });
}

let titleElement = null;
const closed = new Set(); // folders folded in the explorer

function tool(label, hint, action) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.title = hint;
  button.addEventListener("click", action);
  return button;
}

/** The explorer: the files as a tree of folders, folders first. */
function drawTree() {
  const root = { folders: new Map(), files: [] };
  for (const path of files) {
    const parts = path.split("/");
    let node = root;
    for (const part of parts.slice(0, -1)) {
      if (!node.folders.has(part)) node.folders.set(part, { folders: new Map(), files: [] });
      node = node.folders.get(part);
    }
    node.files.push(path);
  }
  const rows = [];
  const walk = (node, prefix, depth) => {
    for (const [name, child] of [...node.folders].sort(([a], [b]) => a.localeCompare(b))) {
      const folder = prefix + name;
      const row = document.createElement("button");
      row.type = "button";
      row.className = "code-folder";
      row.style.paddingLeft = `${8 + depth * 14}px`;
      row.textContent = `${closed.has(folder) ? "▸" : "▾"} ${name}`;
      row.addEventListener("click", () => {
        closed.has(folder) ? closed.delete(folder) : closed.add(folder);
        drawTree();
      });
      rows.push(row);
      if (!closed.has(folder)) walk(child, `${folder}/`, depth + 1);
    }
    for (const path of node.files) {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "code-file";
      row.dataset.path = path;
      row.style.paddingLeft = `${8 + depth * 14 + 12}px`;
      row.textContent = path.slice(path.lastIndexOf("/") + 1);
      row.title = path;
      if (path === current) row.classList.add("open");
      row.addEventListener("click", () => open(path));
      rows.push(row);
    }
  };
  walk(root, "", 0);
  list.replaceChildren(...rows);
  markDirty();
}

async function newFile() {
  const folder = current?.includes("/") ? current.slice(0, current.lastIndexOf("/") + 1) : "scenes/";
  const path = prompt("New file (a path in the project):", `${folder}new_scene.py`)?.trim();
  if (!path) return;
  if (files.includes(path)) return open(path);
  const response = await fetch(`/api/file?path=${encodeURIComponent(path)}`, { method: "POST", body: "" });
  if (!response.ok) {
    status.textContent = (await response.json()).error;
    return;
  }
  await refreshFiles();
  await open(path);
}

async function renameFile() {
  if (current === null) return;
  const path = prompt(`Rename ${current} to:`, current)?.trim();
  if (!path || path === current) return;
  const response = await fetch(`/api/file/rename?path=${encodeURIComponent(current)}`, { method: "POST", body: path });
  if (!response.ok) {
    status.textContent = (await response.json()).error;
    return;
  }
  current = path;
  await refreshFiles();
  titleElement.textContent = current;
}

async function deleteFile() {
  if (current === null || !confirm(`Delete ${current}? This cannot be undone.`)) return;
  const response = await fetch(`/api/file/delete?path=${encodeURIComponent(current)}`, { method: "POST", body: "" });
  if (!response.ok) {
    status.textContent = (await response.json()).error;
    return;
  }
  current = null;
  saved = "";
  editor.set("", "plaintext");
  titleElement.textContent = "";
  await refreshFiles();
}

async function monacoIn(area) {
  try {
    if (!window.require?.config) {
      await new Promise((resolve, reject) => {
        const loader = document.createElement("script");
        loader.src = `${MONACO}/loader.js`;
        loader.onload = resolve;
        loader.onerror = reject;
        document.head.appendChild(loader);
      });
    }
    const monaco = await new Promise((resolve, reject) => {
      window.require.config({ paths: { vs: MONACO } });
      window.require(["vs/editor/editor.main"], resolve, reject);
    });
    const instance = monaco.editor.create(area, { language: "python", theme: "vs-dark" /* the page is dark */, automaticLayout: true, minimap: { enabled: false }, fontSize: 13 });
    instance.onDidChangeModelContent(markDirty);
    return {
      get: () => instance.getValue(),
      set: (text, language) => {
        monaco.editor.setModelLanguage(instance.getModel(), language);
        instance.setValue(text);
      },
      focus: () => instance.focus(),
    };
  } catch (error) {
    console.info("manimx: Monaco did not load, the Code tab uses a plain text box:", error);
    return null;
  }
}

function textAreaIn(area) {
  const text = document.createElement("textarea");
  text.spellcheck = false;
  text.addEventListener("input", markDirty);
  area.append(text);
  return { get: () => text.value, set: (value) => { text.value = value; }, focus: () => text.focus() };
}

async function refreshFiles() {
  const response = await fetch("/api/files");
  files = response.ok ? await response.json() : [];
  drawTree();
}

async function open(path) {
  if (current !== null && path !== current && editor.get() !== saved && !confirm(`${current} has unsaved changes. Leave them?`)) return;
  const response = await fetch(`/api/file?path=${encodeURIComponent(path)}`);
  if (!response.ok) {
    status.textContent = (await response.json()).error;
    return;
  }
  saved = await response.text();
  current = path;
  titleElement.textContent = path;
  for (const row of list.querySelectorAll(".code-file")) row.classList.toggle("open", row.dataset.path === path);
  editor.set(saved, LANGUAGES[path.slice(path.lastIndexOf("."))] ?? "plaintext");
  status.textContent = "";
  markDirty();
}

async function save() {
  if (current === null) return;
  const text = editor.get();
  status.textContent = "Saving…";
  const response = await fetch(`/api/file?path=${encodeURIComponent(current)}`, { method: "POST", body: text });
  const answer = await response.json();
  if (!response.ok) {
    status.textContent = answer.error;
    return;
  }
  saved = text;
  status.textContent = "Saved";
  markDirty();
}

function markDirty() {
  if (!list || current === null) return;
  const dirty = editor.get() !== saved;
  const row = [...list.querySelectorAll(".code-file")].find((item) => item.dataset.path === current);
  if (row) row.classList.toggle("dirty", dirty);
  titleElement.textContent = dirty ? `● ${current}` : current;
  saveButton.disabled = !dirty;
}
