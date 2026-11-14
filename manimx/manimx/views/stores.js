// Where the project's files are kept when the editor runs in the page
// alone (host.js): the store port, with two adapters.
//
//   FolderStore    a real folder on disk, through the File System Access
//                  API (Chrome, Edge): the page edits the project's own
//                  files, as `manimx ui` would
//   BrowserStore   IndexedDB in this browser, for every other browser;
//                  a ZIP brings a project in and takes it out (host.js)
//
// Both answer the same four calls, so host.js never asks which it has:
//
//   files()            [[path, Uint8Array]]: every file of the project
//   write(path, bytes)
//   remove(path)
//   clear()            (BrowserStore only: before a ZIP replaces it)
//
// Paths are relative, with "/". Hidden folders (.venv, .git), caches and
// renders are not read: a project folder may hold a whole environment.

const SKIPPED = new Set(["__pycache__", "renders", "node_modules"]);
const LARGEST = 64 * 2 ** 20; // bytes: a larger file is not copied into the page
const DATABASE = "manimx";

/** Whether this browser can open a real folder (Chrome, Edge). */
export const foldersWork = typeof window.showDirectoryPicker === "function";

function database() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE, 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore("files");
      request.result.createObjectStore("handles");
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function transaction(name, mode, work) {
  const db = await database();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(name, mode);
    const result = work(tx.objectStore(name));
    tx.oncomplete = () => resolve(result.result ?? result);
    tx.onerror = () => reject(tx.error);
  });
}

/** The project in IndexedDB. */
export class BrowserStore {
  kind = "browser";
  name = "this browser";

  async files() {
    const db = await database();
    return new Promise((resolve, reject) => {
      const found = [];
      const request = db.transaction("files").objectStore("files").openCursor();
      request.onsuccess = () => {
        const cursor = request.result;
        if (!cursor) return resolve(found);
        found.push([cursor.key, new Uint8Array(cursor.value)]);
        cursor.continue();
      };
      request.onerror = () => reject(request.error);
    });
  }

  write(path, bytes) {
    return transaction("files", "readwrite", (store) => store.put(bytes, path));
  }

  remove(path) {
    return transaction("files", "readwrite", (store) => store.delete(path));
  }

  clear() {
    return transaction("files", "readwrite", (store) => store.clear());
  }
}

/** The project in a folder on disk (File System Access API). */
export class FolderStore {
  kind = "folder";

  constructor(handle) {
    this.handle = handle;
    this.name = handle.name;
  }

  async files() {
    const found = [];
    const walk = async (folder, prefix) => {
      for await (const [name, entry] of folder.entries()) {
        if (name.startsWith(".") || SKIPPED.has(name)) continue;
        if (entry.kind === "directory") await walk(entry, `${prefix}${name}/`);
        else {
          const file = await entry.getFile();
          if (file.size <= LARGEST) found.push([`${prefix}${name}`, new Uint8Array(await file.arrayBuffer())]);
        }
      }
    };
    await walk(this.handle, "");
    return found;
  }

  async write(path, bytes) {
    const parts = path.split("/");
    let folder = this.handle;
    for (const part of parts.slice(0, -1)) folder = await folder.getDirectoryHandle(part, { create: true });
    const writable = await (await folder.getFileHandle(parts.at(-1), { create: true })).createWritable();
    await writable.write(bytes);
    await writable.close();
  }

  async remove(path) {
    const parts = path.split("/");
    let folder = this.handle;
    try {
      for (const part of parts.slice(0, -1)) folder = await folder.getDirectoryHandle(part);
      await folder.removeEntry(parts.at(-1));
    } catch {
      // gone already
    }
  }

  async clear() {}

  /** Ask for a folder (needs a click); remembered for the next visit. */
  static async pick() {
    const handle = await window.showDirectoryPicker({ id: "manimx-project", mode: "readwrite" });
    await transaction("handles", "readwrite", (store) => store.put(handle, "project"));
    return new FolderStore(handle);
  }

  /** The folder of the last visit: {store, granted} (granted false: a click
   * must ask again), or null. */
  static async remembered() {
    if (!foldersWork) return null;
    const handle = await transaction("handles", "readonly", (store) => store.get("project"));
    if (!handle) return null;
    const granted = (await handle.queryPermission({ mode: "readwrite" })) === "granted";
    return { store: new FolderStore(handle), granted };
  }

  /** Ask again for the remembered folder (needs a click). */
  async allow() {
    return (await this.handle.requestPermission({ mode: "readwrite" })) === "granted";
  }
}

/** Forget the remembered folder (the page uses browser storage again). */
export function forgetFolder() {
  return transaction("handles", "readwrite", (store) => store.delete("project"));
}
