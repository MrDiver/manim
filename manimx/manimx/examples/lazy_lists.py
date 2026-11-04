"""Lists that define themselves: lazy recursive lists in Haskell, as a deck.

Present: ``manimx present manimx.examples.lazy_lists:LazyLists``
Offline: ``python -m manimx.examples.lazy_lists out.mp4``

From ``zero = 0 : zero`` through ``nats`` to
``fib = 0 : 1 : zipWith (+) fib (tail fib)``. Each list slide has a
button that makes the list give its next element live, so the audience
sees an element appear exactly when it is asked for. Clicks step through
the explanations; the speaker notes are each slide's docstring.

Decisions:

* **A list is drawn as cells and a thunk.** Cells are elements already
  computed; the thunk (a dashed box with the expression still to be
  evaluated) is the rest of the list. Asking for one more element turns
  the thunk into a cell and a new thunk one place further on, which is
  what laziness does.
* **The buttons drive fragments** (``self.on("widget:<name>", ...)``):
  every press plays a short animation from that moment, and the slide
  keeps the count on ``self``, so a replay of the recorded presses gives
  the same picture.
* Colors are picked here, as in the showcase project: manimx's classes
  take colors but never choose them.
"""

from __future__ import annotations

import sys

from manimx.animation import Group, Scene
from manimx.animation.presentation import Presentation, offline_timeline
from manimx.userland import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    BulletedList,
    Button,
    Code,
    CurvedArrow,
    DashedLine,
    FadeIn,
    FadeOut,
    Indicate,
    RoundedRectangle,
    TypeCode,
    Typst,
    Write,
)

INK = "#ece6e2"
MUTED = "#8a93a8"
RED = "#e07a5f"
SAND = "#f2cc8f"
GREEN = "#87c2a5"
BLUE = "#5ea3d0"
VIOLET = "#9b8ec4"

PREAMBLE = f'#set text(fill: rgb("{INK}"))\n#show raw: set text(size: 26pt)'
COLORS = {
    "keyword": RED,
    "keyword.operator": SAND,
    "constant.numeric": SAND,
    "storage.type": BLUE,
    "support": VIOLET,
    "entity.name.function": GREEN,
    "comment": MUTED,
}
TITLE = f'#set text(size: 40pt, weight: "bold", fill: rgb("{INK}"))'
HEADING = f'#set text(size: 28pt, weight: "bold", fill: rgb("{INK}"))'
TEXT = f'#set text(size: 24pt, fill: rgb("{INK}"))'
NOTE = f'#set text(size: 18pt, fill: rgb("{MUTED}"))'
NUMBER = f'#set text(size: 24pt, fill: rgb("{INK}"), font: "DejaVu Sans Mono")'
SMALL = f'#set text(size: 15pt, fill: rgb("{MUTED}"), font: "DejaVu Sans Mono")'
LABEL = f'#set text(size: 22pt, weight: "bold", fill: rgb("{INK}"))'

CODE_AT = LEFT * 6.3 + UP * 2.3
CELL = 0.8
"""Width and height of a list cell."""
STEP = 1.0
"""Distance between neighbouring cells."""
BUTTON_AT = (5.2, -3.1)


# -- drawing helpers -------------------------------------------------------------


def heading(text: str) -> Typst:
    return Typst(text, HEADING).move_to(UP * 3.4)


def code(source: str) -> Code:
    return Code(source, "haskell", PREAMBLE, COLORS).move_to(CODE_AT)


def note(text: str) -> Typst:
    """An explanation line under the list."""
    return Typst(text, TEXT).move_to(DOWN * 2.1)


def cell(value: int | str, x: float, y: float, color: str = SAND) -> Group:
    """A computed element: a filled box and its value, the group placed at
    the box's center (so Indicate scales it in place)."""
    box = RoundedRectangle(CELL, CELL, corner_radius=0.1, stroke_color=color, stroke_width=3.0, fill_color=color, fill_opacity=0.15)
    number = Typst(str(value), NUMBER).move_to((0.0, 0.0, 0.0))
    group = Group(box, number)
    group.move_to((x, y, 0.0))
    return group


def thunk(expression: str, x: float, y: float) -> Group:
    """The rest of the list, not evaluated yet: a dashed box holding the
    expression, its left edge at ``x - CELL / 2``, the group placed at the
    box's center."""
    label = Typst(expression, SMALL)
    _, width, _ = _box(label)
    width = max(CELL, width + 0.3)
    w, h = width / 2, CELL / 2
    corners = [(-w, -h), (w, -h), (w, h), (-w, h)]
    edges = [DashedLine((*a, 0.0), (*b, 0.0), dash_length=0.12, stroke_color=MUTED, stroke_width=2.0) for a, b in zip(corners, corners[1:] + corners[:1], strict=True)]
    label.move_to((0.0, 0.0, 0.0))
    group = Group(*edges, label)
    group.move_to((x - CELL / 2 + w, y, 0.0))
    return group


def _box(node: Typst) -> tuple[tuple[float, float], float, float]:
    """Center, width and height of a Typst's glyphs."""
    xs = [float(p[i, 0]) for shape in node.shapes for p in [shape.points.value] for i in range(len(p))]
    ys = [float(p[i, 1]) for shape in node.shapes for p in [shape.points.value] for i in range(len(p))]
    if not xs:
        return (0.0, 0.0), 0.0, 0.0
    return ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2), max(xs) - min(xs), max(ys) - min(ys)


def reveal(scene: Scene, points: BulletedList) -> None:
    """Add ``points`` with every item invisible, so FadeIn shows the items
    one by one where the list was moved to (fading in an item alone would
    add it without the list's own move)."""
    for item in points.items:
        item.set_alpha(0.0)
    scene.add(points)


def button(name: str, text: str) -> tuple[Button, Typst]:
    """A button at the bottom right and its label."""
    widget = Button(name, width=1.8, height=0.7, at=BUTTON_AT)
    label = Typst(text, LABEL).move_to((*BUTTON_AT, 0.0))
    return widget, label


# -- slides -----------------------------------------------------------------------------


class Title(Scene):
    """Today: lists in Haskell that are defined by themselves. Click for the plan."""

    def construct(self) -> None:
        title = Typst("Lists that define themselves", TITLE).move_to(UP * 1.2)
        subtitle = Typst("Lazy recursive lists in Haskell", TEXT.replace(INK, MUTED)).move_to(UP * 0.3)
        self.play(Write(title), run_time=2.0)
        self.play(FadeIn(subtitle, shift=UP * 0.2), run_time=0.6)
        self.next_click(offline=0.8)
        plan = BulletedList(
            "`zero = 0 : zero`: a list that is its own tail",
            "`nats`: each element from the one before",
            "`fib`: the list added to itself",
            "Why it does not loop forever: laziness",
            preamble=TEXT, spacing=0.7,
        ).move_to(DOWN * 1.5)  # fmt: skip
        reveal(self, plan)
        for item in plan.items:
            self.play(FadeIn(item, shift=RIGHT * 0.3), run_time=0.45)


class Zeros(Scene):
    """zero = 0 : zero. The colon puts one element in front of a list; here the
    list in front of which it goes is zero itself. Click to draw it, then
    press unfold a few times: each press asks for one more element."""

    def construct(self) -> None:
        self.title = heading("A list that is its own tail")
        self.play(FadeIn(self.title), run_time=0.5)
        source = code("zero :: [Integer]\nzero = 0 : zero")
        cursor = source.cursor(fill_color=INK, fill_opacity=1.0, stroke_width=0.0)
        self.play(TypeCode(source, cursor, speed=22.0, jitter=0.4))
        self.play(FadeOut(cursor), run_time=0.2)
        self.source = source
        explain = note("`x : xs` is the list with `x` in front of `xs`")
        self.play(source.animate.focus(source.select(" : ")), FadeIn(explain, shift=UP * 0.2), run_time=0.6)
        self.next_click(offline=1.0)

        self.y, self.left = 0.0, -5.6
        first = cell(0, self.left, self.y)
        self.rest = thunk("zero", self.left + STEP, self.y)
        self.loop = CurvedArrow((self.left + STEP + 0.2, self.y + CELL / 2 + 0.05, 0.0), (self.left, self.y + CELL / 2 + 0.05, 0.0), angle=1.6, stroke_color=BLUE)
        explain2 = note("Its tail is `zero` again: the same list, not a copy")
        self.play(source.animate.focus(source.select("0"), source.select("zero", 2)), FadeOut(explain), run_time=0.4)
        self.play(FadeIn(first, shift=DOWN * 0.2), FadeIn(self.rest), run_time=0.7)
        self.play(FadeIn(self.loop), FadeIn(explain2, shift=UP * 0.2), run_time=0.7)
        self.explain = explain2
        self.next_click(offline=1.0)

        self.unfold, label = button("unfold", "unfold")
        self.taken = 1
        self.shown = Typst("take 1 zero = [0]", NUMBER).move_to(DOWN * 3.1 + LEFT * 2.0)
        explain3 = note("Nothing is computed until someone asks: press unfold")
        self.play(source.animate.unfocus(), FadeOut(self.explain), FadeIn(explain3, shift=UP * 0.2), run_time=0.5)
        self.play(FadeIn(self.unfold), FadeIn(label), FadeIn(self.shown), run_time=0.5)
        self.on("widget:unfold", self.more)

    def more(self, _presses: object) -> None:
        if self.taken >= 10:
            self.play(Indicate(self.rest), run_time=0.5)  # enough: the thunk only nods
            return
        x = self.left + self.taken * STEP
        new = cell(0, x, self.y)
        self.play(Indicate(self.rest), run_time=0.3)
        self.play(FadeOut(self.rest), FadeIn(new, shift=DOWN * 0.2), FadeOut(self.loop), run_time=0.4)
        self.taken += 1
        self.rest = thunk("zero", x + STEP, self.y)
        self.loop = CurvedArrow((x + STEP + 0.2, self.y + CELL / 2 + 0.05, 0.0), (self.left, self.y + CELL / 2 + 0.05, 0.0), angle=0.9, stroke_color=BLUE)
        shown = Typst(f"take {self.taken} zero = [{','.join('0' * self.taken)}]", NUMBER).move_to(DOWN * 3.1 + LEFT * 2.0)
        self.play(FadeIn(self.rest), FadeIn(self.loop), FadeOut(self.shown), FadeIn(shown), run_time=0.4)
        self.shown = shown


class Naturals(Scene):
    """nats = 0 : map (+1) nats. Every element is the one before plus one, and
    the one before is already in the list. Press next to compute them."""

    def construct(self) -> None:
        self.play(FadeIn(heading("Each element from the one before")), run_time=0.5)
        source = code("nats :: [Integer]\nnats = 0 : map (+1) nats")
        cursor = source.cursor(fill_color=INK, fill_opacity=1.0, stroke_width=0.0)
        self.play(TypeCode(source, cursor, speed=24.0, jitter=0.4))
        self.play(FadeOut(cursor), run_time=0.2)
        explain = note("`map (+1) nats`: the whole list, one higher, as the tail")
        self.play(source.animate.focus(source.select("map (+1) nats")), FadeIn(explain, shift=UP * 0.2), run_time=0.6)
        self.next_click(offline=1.0)

        self.y, self.left = 0.0, -5.6
        self.values = [0]
        self.cells = [cell(0, self.left, self.y)]
        self.rest = thunk("map (+1) nats", self.left + STEP, self.y)
        explain2 = note("To get element n, take element n - 1 and add one")
        self.play(source.animate.unfocus(), FadeIn(self.cells[0], shift=DOWN * 0.2), FadeIn(self.rest), FadeOut(explain), FadeIn(explain2, shift=UP * 0.2), run_time=0.7)
        self.next_click(offline=0.8)
        self.button, label = button("next", "next")
        self.play(FadeIn(self.button), FadeIn(label), run_time=0.4)
        self.on("widget:next", self.more)

    def more(self, _presses: object) -> None:
        if len(self.values) >= 11:
            self.play(Indicate(self.cells[-1]), run_time=0.5)
            return
        n = len(self.values)
        x = self.left + n * STEP
        before = self.cells[-1]
        plus = Arrow((x - STEP, self.y - CELL / 2 - 0.05, 0.0), (x, self.y - CELL / 2 - 0.05, 0.0), buff=0.1, stroke_color=GREEN)
        label = Typst("+1", SMALL.replace(MUTED, GREEN)).move_to((x - STEP / 2, self.y - CELL / 2 - 0.45, 0.0))
        self.play(Indicate(before), FadeIn(plus), FadeIn(label), run_time=0.4)
        value = self.values[-1] + 1
        new = cell(value, x, self.y)
        self.play(FadeOut(self.rest), FadeIn(new, shift=DOWN * 0.2), run_time=0.4)
        self.rest = thunk("map (+1) …", x + STEP, self.y) if n < 10 else Group()
        self.play(FadeIn(self.rest), FadeOut(plus), FadeOut(label), run_time=0.3)
        self.values.append(value)
        self.cells.append(new)


ROWS = {"fib": 0.9, "tail fib": -0.1, "sums": -1.1}
FIB_LEFT = -2.6
FIB_COLUMNS = 8


class Fibonacci(Scene):
    """fib = 0 : 1 : zipWith (+) fib (tail fib). Write fib and fib without its
    first element under each other; adding them column by column gives fib
    from its third element on. Each sum is immediately part of both rows,
    so the next column can be added. Press next for one column."""

    def construct(self) -> None:
        self.play(FadeIn(heading("The list added to itself")), run_time=0.5)
        source = code("fib :: [Integer]\nfib = 0 : 1 : zipWith (+) fib (tail fib)")
        cursor = source.cursor(fill_color=INK, fill_opacity=1.0, stroke_width=0.0)
        self.play(TypeCode(source, cursor, speed=26.0, jitter=0.4))
        self.play(FadeOut(cursor), run_time=0.2)
        self.source = source
        explain = note("`zipWith (+) xs ys` adds two lists element by element")
        self.play(source.animate.focus(source.select("zipWith (+)")), FadeIn(explain, shift=UP * 0.2), run_time=0.6)
        self.next_click(offline=1.0)

        labels = {
            row: Typst(text, NUMBER.replace(INK, GREEN if row != "sums" else SAND)).move_to((FIB_LEFT - 1.9, y, 0.0))
            for (row, y), text in zip(ROWS.items(), ("fib", "tail fib", "zipWith (+)"), strict=True)
        }
        rule = RoundedRectangle(11.0, 0.02, corner_radius=0.01, fill_color=MUTED, fill_opacity=1.0, stroke_width=0.0).move_to((0.9, (ROWS["tail fib"] + ROWS["sums"]) / 2, 0.0))
        self.values = [0, 1]
        self.fib = [cell(0, FIB_LEFT, ROWS["fib"]), cell(1, FIB_LEFT + STEP, ROWS["fib"])]
        self.tail = [cell(1, FIB_LEFT, ROWS["tail fib"], GREEN)]
        explain2 = note("The first two elements are given: `0 : 1 : …`")
        self.play(source.animate.focus(source.select("0 : 1")), FadeOut(explain), FadeIn(explain2, shift=UP * 0.2), run_time=0.5)
        self.play(*(FadeIn(label) for label in labels.values()), FadeIn(rule), *(FadeIn(c, shift=DOWN * 0.2) for c in (*self.fib, *self.tail)), run_time=0.8)
        self.next_click(offline=1.0)

        explain3 = note("`tail fib` is the same list, shifted one to the left")
        self.play(source.animate.focus(source.select("tail fib")), Indicate(self.tail[0]), FadeOut(explain2), FadeIn(explain3, shift=UP * 0.2), run_time=0.6)
        self.next_click(offline=1.0)

        explain4 = note("Each sum is the next element of fib, and so of tail fib too")
        self.button, label = button("next", "next")
        self.play(source.animate.unfocus(), FadeOut(explain3), FadeIn(explain4, shift=UP * 0.2), FadeIn(self.button), FadeIn(label), run_time=0.5)
        self.explain = explain4
        self.on("widget:next", self.column)

    def column(self, _presses: object) -> None:
        k = len(self.values) - 2  # the column to add
        if k >= FIB_COLUMNS:
            self.play(Indicate(self.fib[-1]), run_time=0.5)
            return
        x = FIB_LEFT + k * STEP
        a, b = self.fib[k], self.tail[k]
        self.play(Indicate(a), Indicate(b), run_time=0.4)
        total = self.values[k] + self.values[k + 1]
        result = cell(total, x, ROWS["sums"], SAND)
        self.play(FadeIn(result, shift=UP * 0.3), run_time=0.35)
        into_fib = cell(total, x + 2 * STEP, ROWS["fib"])
        into_tail = cell(total, x + STEP, ROWS["tail fib"], GREEN)
        up = Arrow((x, ROWS["sums"] + CELL / 2, 0.0), (x + 2 * STEP - 0.2, ROWS["fib"] - CELL / 2, 0.0), buff=0.08, stroke_color=SAND)
        self.play(FadeIn(up), FadeIn(into_fib, shift=DOWN * 0.2), FadeIn(into_tail, shift=DOWN * 0.2), run_time=0.45)
        self.play(FadeOut(up), run_time=0.2)
        self.values.append(total)
        self.fib.append(into_fib)
        self.tail.append(into_tail)


class Laziness(Scene):
    """Why fib does not loop forever: Haskell computes an element only when
    something asks for it, and then only once. take 8 fib asks for eight.
    Press ask to force the next one."""

    def construct(self) -> None:
        self.play(FadeIn(heading("Only what is asked for, only once")), run_time=0.5)
        source = code("take 8 fib")
        self.answer = Code("-- [0,1,1,2,3,5,8,13]", "haskell", PREAMBLE, COLORS).move_to(CODE_AT + DOWN * 0.6)
        self.play(Write(source), run_time=1.0)
        explain = note("Every element starts as a thunk: a promise to compute it")
        self.y, self.left = -0.2, -3.5
        self.thunks = [thunk("?", self.left + i * STEP, self.y) for i in range(8)]
        self.play(*(FadeIn(t) for t in self.thunks), FadeIn(explain, shift=UP * 0.2), run_time=0.7)
        self.explain = explain
        self.next_click(offline=0.8)
        self.button, label = button("ask", "ask")
        explain2 = note("Asking for an element forces it; the ones before are already there")
        self.play(FadeOut(explain), FadeIn(explain2, shift=UP * 0.2), FadeIn(self.button), FadeIn(label), run_time=0.5)
        self.source = source
        self.forced = 0
        self.cells: list[Group] = []
        self.values = [0, 1, 1, 2, 3, 5, 8, 13]
        self.on("widget:ask", self.force)

    def force(self, _presses: object) -> None:
        if self.forced >= 8:
            self.play(Indicate(self.cells[-1]), run_time=0.5)
            return
        k = self.forced
        x = self.left + k * STEP
        self.play(Indicate(self.thunks[k]), run_time=0.3)
        forced = cell(self.values[k], x, self.y)
        self.play(FadeOut(self.thunks[k]), FadeIn(forced, shift=DOWN * 0.2), run_time=0.35)
        self.cells.append(forced)
        self.forced += 1
        if self.forced == 8:
            self.play(Write(self.answer), run_time=0.8)


class Summary(Scene):
    """Sum up. A recursive list is a value that mentions itself; laziness turns
    that into a stream that is computed on demand."""

    def construct(self) -> None:
        self.play(Write(heading("What to remember")), run_time=1.0)
        points = BulletedList(
            "`x : xs`: an element in front of a list",
            "A list may be its own tail: `zero = 0 : zero`",
            "Or built from itself: `nats`, `fib`",
            "Laziness: each element is computed once, when it is needed",
            preamble=TEXT, spacing=0.75,
        ).move_to(DOWN * 0.2)  # fmt: skip
        reveal(self, points)
        for item in points.items:
            self.next_click(offline=0.6)
            self.play(FadeIn(item, shift=RIGHT * 0.3), run_time=0.5)
        self.next_click(offline=0.8)
        final = code("fib = 0 : 1 : zipWith (+) fib (tail fib)").move_to(DOWN * 2.6 + LEFT * 4.6)
        self.play(Write(final), run_time=1.5)


class LazyLists(Presentation):
    def construct(self) -> list[Scene]:
        return [Title(), Zeros(), Naturals(), Fibonacci(), Laziness(), Summary()]


if __name__ == "__main__":
    from manimx.drivers import RenderSettings, VideoFile, render
    from manimx.renderer.config import RenderConfig

    settings = RenderSettings(config=RenderConfig(pixel_width=960, pixel_height=540), fps=30)
    render(offline_timeline(LazyLists), VideoFile(sys.argv[1]), settings)
