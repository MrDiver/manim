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
let list = null, status = null, saveButton = null;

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
  list = document.createElement("select");
  list.title = "The project's file to edit";
  list.addEventListener("change", () => open(list.value));
  saveButton = document.createElement("button");
  saveButton.type = "button";
  saveButton.textContent = "Save";
  saveButton.title = "Save the file (Ctrl+S): the preview shows it at once";
  saveButton.addEventListener("click", save);
  status = document.createElement("span");
  status.className = "code-status";
  head.append(list, saveButton, status);
  const area = document.createElement("div");
  area.className = "code-editor";
  elements.view.append(head, area);
  editor = await monacoIn(area) ?? textAreaIn(area);
  elements.view.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "s") {
      event.preventDefault();
      save();
    }
    event.stopPropagation(); // the timeline's keys (Space, S, Delete) are not for the code
  });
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
  list.replaceChildren(...files.map((name) => new Option(name, name, false, name === current)));
}

async function open(path) {
  if (current !== null && editor.get() !== saved && !confirm(`${current} has unsaved changes. Leave them?`)) {
    list.value = current;
    return;
  }
  const response = await fetch(`/api/file?path=${encodeURIComponent(path)}`);
  if (!response.ok) {
    status.textContent = (await response.json()).error;
    return;
  }
  saved = await response.text();
  current = path;
  list.value = path;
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
  const option = [...list.options].find((item) => item.value === current);
  if (option) option.textContent = dirty ? `● ${current}` : current;
  saveButton.disabled = !dirty;
}
