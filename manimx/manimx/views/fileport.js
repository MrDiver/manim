// A port that plays a player file (manimx/apps/playerfile.py) in the page.
//
// It stands where the Player's Service stands in the Local app: the Player
// view (player.html) sends it Play, Pause and Seek and gets SceneUpdates and
// Changed back, in the port's wire form, through `post`. No Python runs:
// the file already holds every frame's scene changes.
//
//   const port = await FilePort.load(url, post);
//   port.receive(text);       // an up-message from the view
//   port.advance(seconds);    // once per animation frame (ADR-0002)
//
// Seeking applies the updates from the last keyframe (a new stream, the
// whole scene) up to the frame wanted; playing on applies just the next.

const MAGIC = "MXPLAYER";

export class FilePort {
  /** Fetch the player file at `url`; `post` gets each down-message. */
  static async load(url, post) {
    const buffer = await (await fetch(url)).arrayBuffer();
    return new FilePort(buffer, post);
  }

  constructor(buffer, post) {
    const bytes = new Uint8Array(buffer);
    if (new TextDecoder().decode(bytes.subarray(0, MAGIC.length)) !== MAGIC) throw new Error("manimx: not a player file");
    const data = new DataView(buffer);
    const messages = [];
    for (let at = MAGIC.length; at < bytes.length; ) {
      const length = data.getUint32(at, true);
      // A copy each: posting a view of the file's buffer would copy the whole file every time.
      messages.push(bytes.slice(at + 4, at + 4 + length));
      at += 4 + length;
    }
    const text = (message) => JSON.parse(new TextDecoder().decode(message));
    this.header = text(messages[0]);
    this.look = text(messages[1]);
    this.audio = messages[2].length ? new Blob([messages[2]], { type: "audio/wav" }) : null;
    this.updates = messages.slice(3);
    this.post = post;
    this.time = 0;
    this.playing = false;
    this.shown = -1; // the last frame the view has
  }

  /** An up-message from the view (JSON text). */
  receive(text) {
    const message = JSON.parse(text);
    if (message.type === "ViewOpened") this.shown = -1; // a new view: start from a keyframe
    else if (message.type === "Play") {
      if (this.time >= this.header.duration) this.time = 0;
      this.playing = true;
    } else if (message.type === "Pause") this.playing = false;
    else if (message.type === "Seek") this.time = Math.min(Math.max(Number(message.time), 0), this.header.duration);
    this.publish(true);
  }

  /** Let `seconds` pass (the page's frame loop). */
  advance(seconds) {
    if (!this.playing) return;
    this.time = Math.min(this.time + seconds, this.header.duration);
    if (this.time >= this.header.duration) this.playing = false;
    this.publish(false);
  }

  /** Bring the view to the frame at the time, and tell it the state. */
  publish(changed) {
    const frame = Math.min(this.header.frames - 1, Math.floor(this.time * this.header.fps + 1e-9));
    if (frame !== this.shown) {
      const keyframe = this.header.keyframes.filter((k) => k <= frame).pop() ?? 0;
      const from = frame > this.shown && this.shown >= keyframe ? this.shown + 1 : keyframe;
      for (let n = from; n <= frame; n++) this.post(this.updates[n]);
      this.shown = frame;
      changed = true;
    }
    if (changed) this.post(JSON.stringify({ type: "Changed", state: this.state() }));
  }

  /** What the Player view shows besides the picture (as PlayerService.state). */
  state() {
    const { duration, visits, names, notes } = this.header;
    const visit = visits.filter((v) => v.start <= this.time + 1e-12).pop() ?? visits[0];
    return {
      time: this.time, duration, playing: this.playing, exploring: false,
      slide: visit.slide, slides: names.length, slide_name: visit.name, notes: notes[visit.slide - 1], visits,
    };
  }
}
