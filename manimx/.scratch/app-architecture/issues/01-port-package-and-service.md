# 01: The port package and the Service protocol

Spec: [../../../docs/adr/0003-applications-from-packages.md](../../../docs/adr/0003-applications-from-packages.md) (step 1)

**Status:** needs-triage (plan, waiting for the user's go)

**What to build:** One `Port` (web/port.py) does everything the three
ports write three times today; `PresentationPort`, `PlayerPort` and
`DopeSheetPort` become Services that only say what they show. Pictures
come from an injected adapter, so web/port.py no longer imports
`drivers.stills.StillRenderer`.

## The Service protocol (names from today's code)

```python
class Service(Protocol):
    config: RenderConfig            # was probed with getattr in present.py
    effects: tuple[Effect, ...]

    def receive(self, message: Any) -> None: ...   # up-messages it handles
    def advance(self, now: float) -> None: ...     # the clock (dope sheet: nothing)
    def shown(self) -> list[Shown]: ...            # per Output, what it shows
    def state(self) -> dict[str, Any]: ...         # Changed.state
    def widgets(self, output: str) -> WidgetsAt | None: ...  # for Pointer, None: no widgets

@dataclass(frozen=True)
class Shown:
    output: Output        # animation/outputs.py: name and pixel size
    key: StreamKey        # a new key starts a new Update stream (as today)
    revision: Hashable    # same key and revision: same picture, nothing is sent
    frame: ViewFrame | None   # None: nothing to show (NextFrame(None) today)
```

`revision` generalises the hold rule added on 2026-11-12
(`SceneRunner.shown_time`): the presentation gives `(visits, shown_time)`,
the Player `(time, excursion steps)`, the dope sheet `(time, edits)`.

## The Port

```python
class Port:
    def __init__(self, service: Service, pictures: Pictures) -> None: ...
    def attach(self, adapter: Adapter) -> None: ...
    def detach(self, adapter: Adapter) -> None: ...
    def receive(self, message: Any) -> None: ...   # Pointer handled here, the rest to the Service
    def tick(self, now: float) -> None: ...

class Pictures(Protocol):
    def render(self, frame: ViewFrame, config: RenderConfig, effects: tuple) -> bytes: ...
```

Two Pictures adapters, so the seam is real:

- `JpegPictures` (web/pictures.py, imports `StillRenderer`): native hosts.
- `NoPictures`: every view draws itself (the browser app); asking it
  for a picture raises.

The Port owns: the lock, `Views`, the greeting, one picture per
(Output, key, revision) for every view that shows pictures, `SceneStream`s
for views that draw, `LogGrown`, `PointerDrag` + `picture_to_world`, and
one rule for unknown messages (a ValueError the adapter reports, for all
Services alike).

## Files

| File | Change |
|---|---|
| web/port.py | `Port`, `Service`, `Shown`, `Pictures`, `NoPictures`; `PresentationPort` moves out |
| web/pictures.py | new: `JpegPictures` (the only import of `StillRenderer` on the port side) |
| web/present.py | `PresentationService` (from `PresentationPort`); `serve(port)` takes a `Port`; `_Handler` gets its pages as a parameter; no `getattr` probes |
| web/player.py | `PlayerService` (from `PlayerPort`) |
| web/dopesheet.py | `DopeSheetService`; no import of the private `_Handler` |
| web/page.py | `PageHost` builds a `Port(service, NoPictures())` |
| cli/app.py | constructors |
| tests/ | test_port.py, test_player_port.py, test_dope_sheet.py, test_page_host.py keep their assertions; new test_port_service.py with a fake Service |

## Open before building

1. **Renames.** `PresentationPort` → `PresentationService` etc., or keep the
   old names as the Services? (Proposal: rename; the glossary has Service.)
2. **`NextFrame`.** Today the presenter's next slide is its own message
   type. Keep it (the Port maps the Output "next" to it), or one `Frame`
   with an Output name (changes presenter.html)? Proposal: keep for now.

## Done when

- [ ] web/port.py imports nothing from drivers/
- [ ] The three Services have no `Views`, lock, `_jpeg`, `_pointer` or `_publish` of their own
- [ ] test_port_service.py: picture rendered once per revision for many views; a hold sends nothing; a drawing view gets SceneUpdates; an unknown message fails the same for every Service; a pointer press on a widget becomes its Input
- [ ] All existing port tests pass unchanged except names; no test patches a private attribute
- [ ] bench_port.py (scratchpad, 2026-11-12) no slower: 0.59–0.70 ms per tick at talk pace, slide change 20–25 ms
