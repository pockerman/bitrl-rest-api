"""The behaviour that the refactoring fixed or added."""
import pytest

from tests.test_contract import BASE, ENVS, make

TOY_TEXT = [env for env in ENVS if env.has_dynamics]


def test_a_truncated_episode_ends(client):
    # A time limit truncates the episode; the step is the last one, and its info says why
    env = next(e for e in ENVS if e.prefix == "/gymnasium/cart-pole-env")
    idx = make(client, env, options={"max_episode_steps": 3})
    url = f"{BASE}{env.prefix}/{idx}"
    client.post(f"{url}/reset", json={"seed": 1, "options": {}})
    step_types, truncated = [], []
    for action in (0, 1, 0):
        time_step = client.post(f"{url}/step", json={"action": action}).json()["time_step"]
        step_types.append(time_step["step_type"])
        truncated.append(time_step["info"]["truncated"])
    assert step_types == [1, 1, 2]
    assert truncated == [False, False, True]
    client.post(f"{url}/close")


def test_closing_an_unknown_environment_fails(client):
    response = client.post(f"{BASE}/gymnasium/cart-pole-env/not-an-idx/close")
    assert response.status_code == 400
    assert response.json() == {"message": "FAILED"}


def test_closing_twice_fails_the_second_time(client):
    env = next(e for e in ENVS if e.prefix == "/gymnasium/cart-pole-env")
    idx = make(client, env)
    url = f"{BASE}{env.prefix}/{idx}"
    assert client.post(f"{url}/close").status_code == 202
    assert client.post(f"{url}/close").status_code == 400


def test_making_an_unknown_version_is_a_bad_request(client):
    response = client.post(f"{BASE}/gymnasium/cart-pole-env/make",
                           json={"version": "v99", "options": {}})
    assert response.status_code == 400
    assert "CartPole-v99" in response.json()["detail"]["message"]


@pytest.mark.parametrize("env", TOY_TEXT, ids=str)
def test_dynamics_of_a_state(client, env):
    # Without an action, the transitions of every action of the state, keyed by the action
    idx = make(client, env)
    url = f"{BASE}{env.prefix}/{idx}"
    response = client.get(f"{url}/dynamics", params={"state_id": 1})
    assert response.status_code == 200, response.text
    dynamics = response.json()["dynamics"]
    assert isinstance(dynamics, dict) and "0" in dynamics
    for transitions in dynamics.values():
        for p, next_state, reward, done in transitions:
            assert 0.0 <= p <= 1.0 and isinstance(next_state, int) and isinstance(done, bool)

    assert client.get(f"{url}/dynamics", params={"state_id": 100000}).status_code == 400
    client.post(f"{url}/close")


def test_taxi_info_has_the_action_mask(client):
    env = next(e for e in ENVS if e.prefix == "/gymnasium/taxi-env")
    idx = make(client, env)
    url = f"{BASE}{env.prefix}/{idx}"
    info = client.post(f"{url}/reset", json={"seed": 3, "options": {}}).json()["time_step"]["info"]
    assert len(info["action_mask"]) == 6 and set(info["action_mask"]) <= {0, 1}
    info = client.post(f"{url}/step", json={"action": 0}).json()["time_step"]["info"]
    assert len(info["action_mask"]) == 6 and info["truncated"] is False
    client.post(f"{url}/close")


def test_the_restaurant_seats_the_small_party(client):
    prefix = "/restaurant-env"
    idx = make(client, next(e for e in ENVS if e.prefix == prefix))
    url = f"{BASE}{prefix}/{idx}"
    time_step = client.post(f"{url}/reset", json={"seed": 0, "options": {}}).json()["time_step"]
    assert time_step["observation"] == 4
    time_step = client.post(f"{url}/step", json={"action": 1}).json()["time_step"]
    assert time_step["step_type"] == 2 and time_step["reward"] == 50.0
    client.post(f"{url}/close")


def test_the_vector_acrobot(client):
    prefix = f"{BASE}/gymnasium/acrobot-env/v"
    # bitrl's AcrobotV sends the number of copies as an option
    response = client.post(f"{prefix}/make", json={"version": "v1", "options": {"num_envs": 3}})
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["num_envs"] == 3
    url = f"{prefix}/{body['idx']}"
    assert client.get(f"{url}/is-alive").json() == {"result": True}

    response = client.post(f"{url}/reset", json={"seed": 42, "options": {}})
    assert response.status_code == 202, response.text
    time_step = response.json()["time_step"]
    assert time_step["step_types"] == [0, 0, 0]
    assert len(time_step["observations"]) == 3 and len(time_step["observations"][0]) == 6

    response = client.post(f"{url}/step", json={"action": [0, 1, 2]})
    assert response.status_code == 202, response.text
    time_step = response.json()["time_step"]
    assert time_step["step_types"] == [1, 1, 1]
    assert len(time_step["rewards"]) == 3 and len(time_step["infos"]) == 3
    assert time_step["infos"][0]["truncated"] is False

    assert client.post(f"{url}/step", json={"action": [0, 1]}).status_code == 400
    assert client.post(f"{url}/step", json={"action": [0, 1, 7]}).status_code == 400
    assert client.post(f"{url}/close").status_code == 202
    assert client.post(f"{prefix}/nope/step", json={"action": [0, 1, 2]}).status_code == 400
