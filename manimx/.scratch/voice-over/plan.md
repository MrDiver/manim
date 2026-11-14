# Voice-over rebuild (ADR-0004)

Status: in progress, started 2026-11-14

Steps, each committed on its own:

1. [ ] Model: `voice/script.py` anew. Script per scene, sections with ids,
   script and audio words (start, length), takes kept whole, text edits
   matched by line, new lines placed after their predecessor. Tests.
2. [ ] Scene API: `cue` becomes `retime` (scene, compiler, examples, tests).
3. [ ] Timeline: scene events per clip, fixed or coupled to a script word
   (by hand, or automatically by name); a clip's script and takes are
   relative to the clip; no project-wide word events; the old script
   tracks and parts go.
4. [ ] Editor: commands and API for sections, words, takes, couplings;
   edits recompute one scene's clips.
5. [ ] UI: section and word tracks under a scene clip, takes, retime and
   hold drawn apart, right-click menu, snapping, section play and loop,
   deviation between script and audio words, equal gaps.
6. [ ] Example project made anew in the new format.
