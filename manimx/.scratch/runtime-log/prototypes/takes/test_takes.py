"""Two input takes of the Pong slide, stored, chosen, rendered offline."""

import json

import pytest
from talk import GameSlide

from live import Input
from takes import SceneTakes, record, render_take, takes_path


class Steer:
    """A bot: hold the key towards the ball."""

    def __init__(self) -> None:
        self.held = None

    def __call__(self, scene, t):
        want = "right" if scene.ball.position.x.value > scene.paddle.position.x.value else "left"
        if want == self.held:
            return []
        out = [Input(f"key:{self.held}", False)] if self.held else []
        self.held = want
        return out + [Input(f"key:{want}", True)]


def ball_path(runner, times):
    prepared = runner.prepared
    out = []
    for t in times:
        prepared.evaluate(min(t, prepared.duration))
        out.append((round(runner.scene.ball.position.x.value, 6), round(runner.scene.ball.position.y.value, 6)))
    return out


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    (root / "manimx.json").write_text("{}\n")
    idle = record(GameSlide, "idle", until=12.0)
    steered = record(GameSlide, "steered", until=12.0, player=Steer())
    SceneTakes("GameSlide").with_take(idle).with_take(steered).save(root)
    return root


def test_stored_as_tick_name_value(project):
    data = json.loads(takes_path(project, "GameSlide").read_text())
    assert data["chosen"] == "steered"
    assert [t["name"] for t in data["takes"]] == ["idle", "steered"]
    assert data["takes"][0]["inputs"] == []
    assert all(len(i) == 3 and isinstance(i[0], int) for i in data["takes"][1]["inputs"])


def test_chosen_take_renders_offline_deterministically(project):
    takes = SceneTakes.load(project, "GameSlide")
    times = [0.5 * i for i in range(20)]
    a, b = render_take(GameSlide, takes.take()), render_take(GameSlide, takes.take())
    assert a.prepared.duration > 0.5 and ball_path(a, times) == ball_path(b, times)
    assert a.inputs == list(takes.take().inputs)


def test_switching_take_changes_log(project):
    takes = SceneTakes.load(project, "GameSlide")
    steered = render_take(GameSlide, takes.take())
    takes.choose("idle").save(project)
    idle = render_take(GameSlide, SceneTakes.load(project, "GameSlide").take())
    times = [0.5 * i for i in range(20)]
    assert ball_path(steered, times) != ball_path(idle, times)
    # idle: the ball is lost, so the game ends sooner than with the bot (3 hits)
    assert idle.prepared.duration != steered.prepared.duration
    print("durations idle/steered", idle.prepared.duration, steered.prepared.duration)


def test_unknown_take_refused(project):
    with pytest.raises(KeyError):
        SceneTakes.load(project, "GameSlide").choose("nope")
