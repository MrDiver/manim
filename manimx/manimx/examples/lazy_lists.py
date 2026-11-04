"""Lists that define themselves: lazy recursive lists in Haskell, as a deck.

Present: ``manimx present manimx.examples.lazy_lists:LazyLists``
Offline: ``python -m manimx.examples.lazy_lists out.mp4``

From ``zero = 0 : zero`` through ``nats`` to
``fib = 0 : 1 : zipWith (+) fib (tail fib)``. Each list slide has a
button that evaluates one step live, so the audience sees memory change
exactly when something is asked for. Clicks step through the
explanations; the speaker notes are each slide's docstring.

Decisions:

* **The heap slides draw memory as it is**: a cons cell is a box with
  the value and a tail pointer; a thunk is a dashed box with the code
  still to run and arrows to its arguments. ``zero`` is one cell
  pointing at itself; forcing a ``nats`` or ``fib`` thunk replaces it by
  a cell and a new thunk whose arguments point one cell further on.
* **An evaluation panel** shows the reduction steps of each force (the
  rewrite by the defining equation), so the call is visible, not only
  its result.
* The Fibonacci slide keeps the table (``fib`` over ``tail fib``) as the
  intuition before the heap slide shows the mechanism.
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
    Dot,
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


# -- the heap: cons cells, thunks, pointers, and the evaluation trace ------------

HEAP_Y = -0.1
HEAD, TAIL = 0.8, 0.45
"""Widths of a cons cell's head (the value) and tail (the pointer) parts."""
EVAL = f'#set text(size: 18pt, fill: rgb("{INK}"), font: "DejaVu Sans Mono")'
CAPTION_Y = -1.35
EVAL_ROWS = (-1.8, -2.25, -2.7)
PANEL_X = -6.3
RIGHT_X = 2.6
"""Left edge of the facts beside the trace (legend, counters)."""
HEAP_LEFT, SLOT = -5.6, 1.6
"""Center of the first heap slot, and the distance between slots."""
NAT_SLOTS = 8


def slot(i: int) -> float:
    """The center of heap slot ``i``."""
    return HEAP_LEFT + i * SLOT


def left_text(text: str, preamble: str, x: float, y: float) -> Typst:
    """Typst whose left edge is at ``x``."""
    node = Typst(text, preamble)
    _, width, _ = _box(node)
    return node.move_to((x + width / 2, y, 0.0))


def heap_note(text: str) -> Typst:
    """An explanation line at the bottom left (the heap slides keep the middle for the trace)."""
    return left_text(text, TEXT, PANEL_X, -3.45)


def cons(value: int, x: float, y: float = HEAP_Y, color: str = SAND) -> Group:
    """A cons cell ``value : •`` centered at ``x``: the head holds the
    value, the tail a dot where its pointer starts. Built at the origin,
    then moved, so Indicate scales it in place."""
    w = (HEAD + TAIL) / 2
    head = RoundedRectangle(HEAD, CELL, corner_radius=0.08, stroke_color=color, stroke_width=3.0, fill_color=color, fill_opacity=0.15).move_to((-w + HEAD / 2, 0.0, 0.0))
    tail = RoundedRectangle(TAIL, CELL, corner_radius=0.08, stroke_color=color, stroke_width=3.0, fill_opacity=0.0).move_to((w - TAIL / 2, 0.0, 0.0))
    number = Typst(str(value), NUMBER).move_to((-w + HEAD / 2, 0.0, 0.0))
    dot = Dot(radius=0.07, fill_color=INK, fill_opacity=1.0, stroke_width=0.0).move_to((w - TAIL / 2, 0.0, 0.0))
    group = Group(head, tail, number, dot)
    group.move_to((x, y, 0.0))
    return group


def head_x(x: float) -> float:
    """The center of the head of the cons cell centered at ``x``."""
    return x - (HEAD + TAIL) / 2 + HEAD / 2


def tail_x(x: float) -> float:
    """The tail dot of the cons cell centered at ``x``."""
    return x + (HEAD + TAIL) / 2 - TAIL / 2


def left_edge(x: float) -> float:
    """The left edge of a heap object in the slot centered at ``x``."""
    return x - (HEAD + TAIL) / 2


def heap_thunk(expression: str, x: float, y: float = HEAP_Y) -> Group:
    """A thunk in the slot centered at ``x``: its left edge where a cons
    cell's would be, so the pointer to it stays when it is replaced."""
    return thunk(expression, left_edge(x) + CELL / 2, y)


def pointer(x: float, to: float, y: float = HEAP_Y) -> Arrow:
    """A tail pointer from the cell centered at ``x`` to the object whose left edge is ``to``."""
    return Arrow((tail_x(x), y, 0.0), (to, y, 0.0), buff=0.04, stroke_color=INK, stroke_width=3.0, tip_length=0.18)


def argument(start: float, cell_x: float, color: str, y: float = HEAP_Y) -> CurvedArrow:
    """A thunk's argument: an arc under the heap from ``start`` on the
    thunk's bottom to the head of the cell centered at ``cell_x``."""
    bottom = y - CELL / 2 - 0.02
    return CurvedArrow((start, bottom, 0.0), (head_x(cell_x), bottom, 0.0), angle=-1.3, stroke_color=color, stroke_width=3.0)


def name_tag(name: str, x: float, y: float = HEAP_Y) -> Group:
    """The variable ``name`` above the heap object in the slot centered at ``x``, pointing at it."""
    label = Typst(name, NUMBER.replace(INK, GREEN)).move_to((head_x(x), y + 1.05, 0.0))
    arrow = Arrow((head_x(x), y + 0.82, 0.0), (head_x(x), y + CELL / 2, 0.0), buff=0.05, stroke_color=GREEN, stroke_width=3.0, tip_length=0.18)
    return Group(label, arrow)


class Trace:
    """The evaluation panel: a caption and up to three lines, replaced as a
    whole on each step. A line may start with ``=`` (escaped here: in Typst
    markup a leading ``=`` makes a heading)."""

    def __init__(self, scene: Scene) -> None:
        self.scene = scene
        self.lines: list[Typst] = []
        caption = left_text("evaluation", NOTE, PANEL_X, CAPTION_Y)
        scene.play(FadeIn(caption), run_time=0.3)

    def show(self, *lines: tuple[str, str], run_time: float = 0.35) -> None:
        """Replace the lines by ``lines``, each (text, color), in one short animation."""
        new = [
            left_text(text.replace("=", "\\=", 1) if text.startswith("=") else text, EVAL.replace(INK, color), PANEL_X, y)
            for (text, color), y in zip(lines, EVAL_ROWS, strict=False)
        ]  # fmt: skip
        self.scene.play(*(FadeOut(line) for line in self.lines), *(FadeIn(line, shift=RIGHT * 0.2) for line in new), run_time=run_time)
        self.lines = new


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
            "In memory: cells, thunks, and what forcing does",
            preamble=TEXT, spacing=0.7,
        ).move_to(DOWN * 1.5)  # fmt: skip
        reveal(self, plan)
        for item in plan.items:
            self.play(FadeIn(item, shift=RIGHT * 0.3), run_time=0.45)


ZERO_X = -5.0
TAKE_ZERO = [
    ("take 4 zero", "look up zero: the one cell"),
    ("0 : take 3 zero", "take n (x : xs) = x : take (n - 1) xs"),
    ("0 : 0 : take 2 zero", "the tail is zero again: the same cell"),
    ("0 : 0 : 0 : take 1 zero", "the same cell, a third time"),
    ("0 : 0 : 0 : 0 : take 0 zero", "the same cell, a fourth time"),
    ("[0, 0, 0, 0]", "take 0 of anything is [ ]"),
]


class Zeros(Scene):
    """zero = 0 : zero. The colon puts one element in front of a list; here the
    list in front of which it goes is zero itself. In memory that is ONE
    cell whose tail points back at itself. Press step: take 4 zero walks
    round the same cell four times; memory never grows."""

    def construct(self) -> None:
        self.play(FadeIn(heading("A list that is its own tail")), run_time=0.5)
        source = code("zero :: [Integer]\nzero = 0 : zero")
        cursor = source.cursor(fill_color=INK, fill_opacity=1.0, stroke_width=0.0)
        self.play(TypeCode(source, cursor, speed=22.0, jitter=0.4))
        self.play(FadeOut(cursor), run_time=0.2)
        explain = heap_note("`x : xs` is a cell: the value `x` and a pointer to the list `xs`")
        self.play(source.animate.focus(source.select(" : ")), FadeIn(explain, shift=UP * 0.2), run_time=0.6)
        self.next_click(offline=1.0)

        tag = name_tag("zero", ZERO_X)
        self.cell = cons(0, ZERO_X)
        right = left_edge(ZERO_X) + HEAD + TAIL + 0.03  # out of the tail's right side, round under the cell, into the head
        self.loop = CurvedArrow((right, HEAP_Y, 0.0), (head_x(ZERO_X), HEAP_Y - CELL / 2 - 0.03, 0.0), angle=-3.6, stroke_color=BLUE, stroke_width=3.0)
        explain2 = heap_note("In memory `zero` is one cell; its tail points back at itself")
        self.play(source.animate.focus(source.select("0", line=2), source.select("zero", 2)), FadeOut(explain), run_time=0.4)
        self.play(FadeIn(tag), FadeIn(self.cell, shift=DOWN * 0.2), run_time=0.6)
        self.play(FadeIn(self.loop), FadeIn(explain2, shift=UP * 0.2), run_time=0.7)
        self.next_click(offline=1.0)

        explain3 = heap_note("`take 4 zero`: press step to evaluate it one step at a time")
        self.play(source.animate.unfocus(), FadeOut(explain2), FadeIn(explain3, shift=UP * 0.2), run_time=0.5)
        self.trace = Trace(self)
        self.trace.show((TAKE_ZERO[0][0], INK), (TAKE_ZERO[0][1], MUTED))
        self.button, label = button("step", "step")
        self.play(FadeIn(self.button), FadeIn(label), run_time=0.4)
        self.steps = 0
        self.on("widget:step", self.step)

    def step(self, _presses: object) -> None:
        if self.steps + 1 >= len(TAKE_ZERO):
            self.play(Indicate(self.cell), run_time=0.5)  # done: the result only nods
            return
        self.steps += 1
        if self.steps < len(TAKE_ZERO) - 1:  # this step looks zero up
            self.play(Indicate(self.cell), Indicate(self.loop), run_time=0.5)
        text, why = TAKE_ZERO[self.steps]
        self.trace.show((TAKE_ZERO[self.steps - 1][0], MUTED), ("= " + text, INK), (why, MUTED))


class Naturals(Scene):
    """nats = 0 : map (+1) nats. Every element is the one before plus one, and
    the one before is already in the list. Press next to compute them."""

    def construct(self) -> None:
        self.play(FadeIn(heading("Each element from the one before")), run_time=0.5)
        source = code("nats :: [Integer]\nnats = 0 : map (+1) nats")
        cursor = source.cursor(fill_color=INK, fill_opacity=1.0, stroke_width=0.0)
        self.play(TypeCode(source, cursor, speed=24.0, jitter=0.4))
        self.play(FadeOut(cursor), run_time=0.2)
        explain = heap_note("`map (+1) nats`: the whole list, one higher, as the tail")
        self.play(source.animate.focus(source.select("map (+1) nats")), FadeIn(explain, shift=UP * 0.2), run_time=0.6)
        self.next_click(offline=1.0)

        self.values = [0]
        self.cells = [cons(0, slot(0))]
        self.rest = heap_thunk("map (+1)", slot(1))
        self.links = [pointer(slot(0), left_edge(slot(1)))]
        self.uses = argument(left_edge(slot(1)) + 0.45, slot(0), BLUE)
        explain2 = heap_note("The tail is a thunk: unevaluated code with a pointer to its argument")
        self.play(FadeIn(name_tag("nats", slot(0))), FadeIn(self.cells[0], shift=DOWN * 0.2), FadeOut(explain), run_time=0.6)
        self.play(FadeIn(self.links[0]), FadeIn(self.rest), run_time=0.5)
        self.play(FadeIn(self.uses), FadeIn(explain2, shift=UP * 0.2), run_time=0.6)
        self.next_click(offline=1.0)

        explain3 = heap_note("Press force: the thunk is evaluated once and replaced by a cell")
        self.play(source.animate.unfocus(), FadeOut(explain2), FadeIn(explain3, shift=UP * 0.2), run_time=0.5)
        self.trace = Trace(self)
        self.trace.show(("map (+1) xs", INK), ("its argument xs is the cell 0", MUTED))
        self.button, label = button("force", "force")
        self.play(FadeIn(self.button), FadeIn(label), run_time=0.4)
        self.on("widget:force", self.force)

    def force(self, _presses: object) -> None:
        n = len(self.values)  # the thunk's slot
        if n >= NAT_SLOTS:
            self.play(Indicate(self.cells[-1]), run_time=0.5)
            return
        x, v = self.values[-1], self.values[-1] + 1
        self.play(Indicate(self.rest), Indicate(self.cells[-1]), run_time=0.4)
        self.trace.show(("force map (+1) xs", MUTED), (f"xs = {x} : rest", INK), (f"= ({x} + 1) : map (+1) rest", INK))
        new = cons(v, slot(n))
        self.play(FadeOut(self.rest), FadeOut(self.uses), FadeIn(new, shift=DOWN * 0.2), run_time=0.4)
        self.values.append(v)
        self.cells.append(new)
        if n + 1 < NAT_SLOTS:  # rest is the cell just made: the new thunk points at it
            self.rest = heap_thunk("map (+1)", slot(n + 1))
            link = pointer(slot(n), left_edge(slot(n + 1)))
            self.uses = argument(left_edge(slot(n + 1)) + 0.45, slot(n), BLUE)
            self.play(FadeIn(link), FadeIn(self.rest), FadeIn(self.uses), run_time=0.35)
        else:
            self.rest = self.uses = Group()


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


FIB_SLOTS = 8
XS, YS = 0.35, 0.85
"""Where the arguments xs and ys leave the bottom of the zipWith thunk."""


class Memory(Scene):
    """fib in memory. fib is two cells and then a thunk: zipWith (+) xs ys,
    with xs and ys pointing INTO fib itself. Forcing it needs only the two
    cells it points at, which are already there: one addition, no
    recursion. The thunk is replaced by the new cell, and the new thunk's
    pointers move one cell on. Each element costs one addition, ever."""

    def construct(self) -> None:
        self.play(FadeIn(heading("fib in memory: each element computed once")), run_time=0.5)
        source = code("fib = 0 : 1 : zipWith (+) fib (tail fib)\nzipWith f (a : as) (b : bs) = f a b : zipWith f as bs")
        self.play(Write(source), run_time=1.5)
        explain = heap_note("Before anyone asks: two cells, then a thunk")
        self.values = [0, 1]
        self.cells = [cons(0, slot(0)), cons(1, slot(1))]
        self.play(FadeIn(name_tag("fib", slot(0))), *(FadeIn(c, shift=DOWN * 0.2) for c in self.cells), FadeIn(explain, shift=UP * 0.2), run_time=0.7)
        self.play(FadeIn(pointer(slot(0), left_edge(slot(1)))), run_time=0.3)
        self.rest = heap_thunk("zipWith (+)", slot(2))
        self.play(FadeIn(pointer(slot(1), left_edge(slot(2)))), FadeIn(self.rest), run_time=0.5)
        self.next_click(offline=1.0)

        self.xs, self.ys = self._arguments(2)
        explain2 = heap_note("Its arguments point into fib itself: xs at fib, ys at tail fib")
        legend = left_text(
            f'#text(fill: rgb("{GREEN}"))[xs] = fib,  #text(fill: rgb("{BLUE}"))[ys] = tail fib', EVAL, RIGHT_X, EVAL_ROWS[0]
        )  # fmt: skip
        self.play(source.animate.focus(source.select("fib", 1), source.select("tail fib")), FadeOut(explain), run_time=0.4)
        self.play(FadeIn(self.xs), FadeIn(self.ys), FadeIn(legend), FadeIn(explain2, shift=UP * 0.2), run_time=0.7)
        self.next_click(offline=1.0)

        explain3 = heap_note("Press force: one addition replaces the thunk by a cell")
        self.play(source.animate.unfocus(), FadeOut(explain2), FadeIn(explain3, shift=UP * 0.2), run_time=0.5)
        self.trace = Trace(self)
        self.trace.show(("take 8 fib asks for the next element", MUTED))
        self.additions = left_text("additions: 0", EVAL.replace(INK, SAND), RIGHT_X, EVAL_ROWS[1])
        self.button, label = button("force", "force")
        self.play(FadeIn(self.additions), FadeIn(self.button), FadeIn(label), run_time=0.4)
        self.forced = 0
        self.on("widget:force", self.force)

    def _arguments(self, n: int) -> tuple[CurvedArrow, CurvedArrow]:
        """The arrows of the thunk in slot ``n``: xs to cell n - 2, ys to cell n - 1."""
        left = left_edge(slot(n))
        return argument(left + XS, slot(n - 2), GREEN), argument(left + YS, slot(n - 1), BLUE)

    def force(self, _presses: object) -> None:
        n = len(self.values)  # the thunk's slot
        if n >= FIB_SLOTS:
            self.play(Indicate(self.cells[-1]), run_time=0.5)
            return
        a, b = self.values[n - 2], self.values[n - 1]
        self.play(Indicate(self.rest), Indicate(self.cells[n - 2]), Indicate(self.cells[n - 1]), run_time=0.4)
        self.trace.show(
            ("force zipWith (+) xs ys", MUTED),
            (f"xs = {a} : as,  ys = {b} : bs  (both there)", INK),
            (f"= ({a} + {b}) : zipWith (+) as bs", INK),
        )  # fmt: skip
        new = cons(a + b, slot(n))
        self.forced += 1
        additions = left_text(f"additions: {self.forced}", EVAL.replace(INK, SAND), RIGHT_X, EVAL_ROWS[1])
        self.play(FadeOut(self.rest), FadeOut(self.xs), FadeOut(self.ys), FadeIn(new, shift=DOWN * 0.2), FadeOut(self.additions), FadeIn(additions), run_time=0.4)
        self.values.append(a + b)
        self.cells.append(new)
        self.additions = additions
        if n + 1 < FIB_SLOTS:  # as and bs are one cell on: the new thunk's arguments
            self.rest = heap_thunk("zipWith (+)", slot(n + 1))
            self.xs, self.ys = self._arguments(n + 1)
            self.play(FadeIn(pointer(slot(n), left_edge(slot(n + 1)))), FadeIn(self.rest), FadeIn(self.xs), FadeIn(self.ys), run_time=0.35)
        else:
            self.rest, self.xs, self.ys = Group(), Group(), Group()


class Summary(Scene):
    """Sum up. A recursive list is a value that mentions itself; laziness turns
    that into a stream that is computed on demand."""

    def construct(self) -> None:
        self.play(Write(heading("What to remember")), run_time=1.0)
        points = BulletedList(
            "`x : xs`: an element in front of a list",
            "A list may be its own tail: `zero = 0 : zero`",
            "Or built from itself: `nats`, `fib`",
            "A thunk is code not run yet; forcing replaces it by its value",
            "So each element is computed once, when it is needed",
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
        return [Title(), Zeros(), Naturals(), Fibonacci(), Memory(), Summary()]


if __name__ == "__main__":
    from manimx.drivers import RenderSettings, VideoFile, render
    from manimx.renderer.config import RenderConfig

    settings = RenderSettings(config=RenderConfig(pixel_width=960, pixel_height=540), fps=30)
    render(offline_timeline(LazyLists), VideoFile(sys.argv[1]), settings)
