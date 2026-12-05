"""The HTTP contract that bitrl's C++ client, bitrl::network::RESTRLEnvClient, relies on.

For every environment: the paths, the status codes it checks (201 for make, 202 for reset, step
and close) and the keys it reads from the responses.
"""
from dataclasses import dataclass, field
from typing import Any, Optional

import pytest

BASE = "/api"


@dataclass
class Env:
    prefix: str
    action: Any
    bad_action: Optional[Any] = None
    options: dict = field(default_factory=dict)
    has_dynamics: bool = False

    def __str__(self) -> str:
        return self.prefix


ENVS = [
    Env("/gymnasium/frozen-lake-env", 1, has_dynamics=True,
        options={"map_name": "4x4", "is_slippery": True, "max_episode_steps": 500}),
    Env("/gymnasium/taxi-env", 0, has_dynamics=True, options={"max_episode_steps": 500}),
    Env("/gymnasium/cliff-walking-env", 0, has_dynamics=True, options={"max_episode_steps": 500}),
    Env("/gymnasium/black-jack-env", 1, bad_action=5, options={"natural": False, "sab": False}),
    Env("/gymnasium/cart-pole-env", 1, bad_action=5),
    Env("/gymnasium/mountain-car-env", 2, bad_action=5, options={"max_episode_steps": 200}),
    Env("/gymnasium/acrobot-env", 2, bad_action=5, options={"max_episode_steps": 200}),
    Env("/gymnasium/pendulum-env", 0.5, bad_action=5.0, options={"g": 10.0}),
    Env("/gymnasium/lunar-lander-discrete-env", 2, bad_action=7),
    Env("/gymnasium/lunar-lander-continuous-env", [0.5, 0.0], bad_action=[0.5]),
    Env("/gdrl/gym-walk-env", 1, bad_action=5, has_dynamics=True),
]

TIME_STEP_KEYS = {"step_type", "reward", "discount", "observation", "info"}


def make(client, env: Env, options: Optional[dict] = None) -> str:
    response = client.post(f"{BASE}{env.prefix}/make",
                           json={"version": None, "options": env.options if options is None else options})
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["message"] == "OK"
    assert isinstance(body["idx"], str) and body["idx"]
    return body["idx"]


@pytest.fixture(params=ENVS, ids=str)
def env(request) -> Env:
    return request.param


def test_make_reset_step_close(client, env):
    idx = make(client, env)
    url = f"{BASE}{env.prefix}/{idx}"

    response = client.get(f"{BASE}{env.prefix}/copies")
    assert response.status_code == 200
    assert response.json()["copies"] >= 1

    assert client.get(f"{url}/is-alive").json() == {"result": True}

    # bitrl sends the options of reset as a JSON object, or null
    for options in ({}, None):
        response = client.post(f"{url}/reset", json={"seed": 42, "options": options})
        assert response.status_code == 202, response.text
        time_step = response.json()["time_step"]
        assert TIME_STEP_KEYS <= time_step.keys()
        assert time_step["step_type"] == 0
        assert time_step["discount"] == 1.0

    response = client.post(f"{url}/step", json={"action": env.action})
    assert response.status_code == 202, response.text
    time_step = response.json()["time_step"]
    assert TIME_STEP_KEYS <= time_step.keys()
    assert time_step["step_type"] in (1, 2)
    assert isinstance(time_step["reward"], (int, float))

    response = client.post(f"{url}/close")
    assert response.status_code == 202
    assert response.json() == {"message": "OK"}
    assert client.get(f"{url}/is-alive").json() == {"result": False}


def test_make_with_default_options(client, env):
    idx = make(client, env, options={})
    assert client.post(f"{BASE}{env.prefix}/{idx}/close").status_code == 202


def test_a_bad_action_is_rejected(client, env):
    if env.bad_action is None:
        pytest.skip("the environment does not check its actions")
    idx = make(client, env)
    url = f"{BASE}{env.prefix}/{idx}"
    client.post(f"{url}/reset", json={"seed": 42, "options": {}})
    assert client.post(f"{url}/step", json={"action": env.bad_action}).status_code == 400
    client.post(f"{url}/close")


def test_an_unknown_environment_is_rejected(client, env):
    url = f"{BASE}{env.prefix}/not-an-idx"
    assert client.get(f"{url}/is-alive").json() == {"result": False}
    assert client.post(f"{url}/reset", json={"seed": 42, "options": {}}).status_code == 400
    assert client.post(f"{url}/step", json={"action": env.action}).status_code == 400


def test_dynamics(client, env):
    if not env.has_dynamics:
        pytest.skip("the environment has no dynamics")
    if env.prefix == "/gdrl/gym-walk-env":
        pytest.xfail("GymWalk returns numpy ints, which JSONResponse cannot encode")
    idx = make(client, env)
    url = f"{BASE}{env.prefix}/{idx}"

    # bitrl asks for a state and an action: a list of (probability, next state, reward, done)
    response = client.get(f"{url}/dynamics", params={"state_id": 1, "action_id": 0})
    assert response.status_code == 200, response.text
    transitions = response.json()["dynamics"]
    assert len(transitions) >= 1
    for p, next_state, reward, done in transitions:
        assert 0.0 <= p <= 1.0
        assert isinstance(next_state, int)
        assert isinstance(reward, (int, float))
        assert isinstance(done, bool)
    client.post(f"{url}/close")


def test_api_info(client):
    assert client.get(f"{BASE}/api-info/gymnasium").status_code == 200
    response = client.get(f"{BASE}/api-info/gymnasium/envs")
    assert response.status_code == 200
    assert isinstance(response.json()["envs"], list)
