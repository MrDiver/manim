"""InputTakes (spec "Takes", ticket 14): a run's inputs saved in
``takes/<Scene>.json``, one chosen per scene, replayed by offline
preparing. Ported from prototypes/takes."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from manimx.animation.runner import Input
from manimx.animation.takes import SceneTakes, TakeMismatch, record, render_take, takes_path
from manimx.project import Project, ProjectError

PROJECT = Path(__file__).parent / "projects" / "pong"
sys.path.insert(0, str(PROJECT))
from pong_slide import FastPong, Pong  # noqa: E402


class Steer:
    """A bot: hold the key towards the ball."""

    def __init__(self) -> None:
        self.held = None

    def __call__(self, scene, t):
        game = scene.game
        want = "right" if game.ball.position.x.value > game.paddle.position.x.value else "left"
        if want == self.held:
            return []
        out = [Input(f"key:{self.held}", False)] if self.held else []
        self.held = want
        return [*out, Input(f"key:{want}", True)]


def path_of(runner, times):
    """The ball's position at ``times`` in the prepared scene."""
    prepared, ball = runner.prepared, runner.scene.game.ball
    out = []
    for t in times:
        prepared.plan.evaluate(min(t, prepared.duration))
        out.append((round(prepared.plan.value(ball.position.x), 6), round(prepared.plan.value(ball.position.y), 6)))
    return out


TIMES = [0.5 * i for i in range(24)]


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("pong")
    shutil.copytree(PROJECT, root, dirs_exist_ok=True)
    idle = record(Pong, "idle", until=12.0)
    steered = record(Pong, "steered", until=12.0, player=Steer())
    SceneTakes("Pong").with_take(idle).with_take(steered).save(root)
    return root


def test_stored_as_tick_name_value(project):
    data = json.loads(takes_path(project, "Pong").read_text())
    assert data["chosen"] == "steered"
    assert [t["name"] for t in data["takes"]] == ["idle", "steered"]
    assert data["takes"][0]["inputs"] == []
    assert all(len(i) == 3 and isinstance(i[0], int) for i in data["takes"][1]["inputs"])


def test_chosen_take_renders_offline_deterministically(project):
    take = SceneTakes.load(project, "Pong").take()
    a, b = render_take(Pong, take), render_take(Pong, take)
    assert a.prepared.duration > 2.0 and path_of(a, TIMES) == path_of(b, TIMES)
    assert a.inputs == list(take.inputs)


def test_project_prepare_replays_the_chosen_take(project):
    steered = Project.load(project).prepare("Pong")
    assert steered.duration == pytest.approx(render_take(Pong, SceneTakes.load(project, "Pong").take()).prepared.duration)
    SceneTakes.load(project, "Pong").choose("idle").save(project)
    try:
        idle = Project.load(project).prepare("Pong")
    finally:
        SceneTakes.load(project, "Pong").choose("steered").save(project)
    # idle: the ball is lost, so the game ends sooner than with the bot (3 hits)
    assert idle.duration < steered.duration


def test_no_take_prepares_the_static_scene(tmp_path):
    shutil.copytree(PROJECT, tmp_path, dirs_exist_ok=True)
    assert Project.load(tmp_path).prepare("Pong").duration == pytest.approx(Pong().prepare().duration)


def test_unknown_take_refused(project):
    with pytest.raises(KeyError):
        SceneTakes.load(project, "Pong").choose("nope")


def test_take_that_no_longer_fits_the_code_is_reported(project):
    take = SceneTakes.load(project, "Pong").take("steered")
    with pytest.raises(TakeMismatch, match="steered"):
        render_take(FastPong, take)


def test_project_reports_a_take_that_no_longer_fits(project):
    data = json.loads(takes_path(project, "Pong").read_text())
    data["takes"][1]["ends"] = [5]  # as if recorded against other code
    path = project / "takes" / "Moved.json"
    path.write_text(json.dumps(data))
    loaded = Project.load(project)
    loaded.add_scene("Moved", "pong_slide", "Pong")
    try:
        with pytest.raises(ProjectError, match="steered"):
            loaded.prepare("Moved")
    finally:
        path.unlink()


def test_take_cut_off_mid_game_ends_the_game_and_runs_the_outro():
    take = record(Pong, "short", until=3.0)
    assert take.inputs[-1][1] == "paddle:end"
    runner = render_take(Pong, take)
    assert runner.live_game is None
    # the outro ran: the title went up 2 in the intro and down 1 in the outro
    prepared = runner.prepared
    prepared.plan.evaluate(prepared.duration)
    assert prepared.plan.value(runner.scene.title.position.y) == pytest.approx(1.0)
