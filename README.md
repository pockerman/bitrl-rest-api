# bitrl-envs-api

A REST API for reinforcement learning environments, built with <a href="https://fastapi.tiangolo.com/">FastAPI</a>.
Every environment has the same Gymnasium-like endpoints: make, reset, step and close. The C++
library <a href="https://github.com/pockerman/bitrl">bitrl</a> uses it, through
`bitrl::network::RESTRLEnvClient`.

The interactive documentation, generated from the code, is at `http://<host>:8001/docs` when the
server runs.

## Versions

Every endpoint is under `/api/v1`. The `v1` is the major version of the API: it changes only with a
change that breaks the clients, and then the paths move to `/api/v2`. The version of the server,
`1.0.0`, is in `pyproject.toml`, and the server tells it:

```commandline
GET /api/v1/api-info/version
```

```json
{"version": "1.0.0", "api_version": "v1"}
```

Releases follow [semantic versioning](https://semver.org/), from the
[conventional commits](https://www.conventionalcommits.org/) merged into main: a `fix:` makes a
patch release, a `feat:` a minor one, and a `feat!:` or a `BREAKING CHANGE:` footer a major one,
with a new API version.

## Running the server

Locally, with [uv](https://docs.astral.sh/uv/):

```commandline
uv sync
uv run --no-sync python -m fastapi run main.py --host 0.0.0.0 --port 8001
```

`python -m fastapi` makes sure that the FastAPI of the project's environment runs, not another one
on the `PATH`. The `entrypoint.sh` script runs the server too.

With the Docker image of a release, from the
[GitHub Container Registry](https://github.com/pockerman/bitrl-rest-api/pkgs/container/bitrl-rest-api):

```commandline
docker run -p 8001:8001 ghcr.io/pockerman/bitrl-rest-api:1
```

The image is tagged with the version of each release, `1.0.0`, and with `1.0`, `1` and `latest`
for the newest. `1` is the newest release of API v1. To build the image yourself:

```commandline
docker build -t bitrl-rest-api .
docker run -p 8001:8001 bitrl-rest-api
```

The tests:

```commandline
uv run pytest
```

## Environments

The endpoints of an environment are under `/api/v1` and its prefix, for example
`http://localhost:8001/api/v1/gymnasium/cart-pole-env/make`.

| Environment | Prefix | Version | Action | Observation |
|---|---|---|---|---|
| FrozenLake | `/gymnasium/frozen-lake-env` | `v1` | `int`: 0 left, 1 down, 2 right, 3 up | `int`, the cell |
| Taxi | `/gymnasium/taxi-env` | `v3` | `int`, 0 to 5 | `int`, the state |
| CliffWalking | `/gymnasium/cliff-walking-env` | `v1` | `int`: 0 up, 1 right, 2 down, 3 left | `int`, the cell |
| Blackjack | `/gymnasium/black-jack-env` | `v1` | `int`: 0 stick, 1 hit | `[player sum, dealer card, usable ace]` |
| CartPole | `/gymnasium/cart-pole-env` | `v1` | `int`: 0 push left, 1 push right | 4 floats |
| MountainCar | `/gymnasium/mountain-car-env` | `v0` | `int`: 0 left, 1 none, 2 right | 2 floats |
| Acrobot | `/gymnasium/acrobot-env` | `v1` | `int`: torque 0 is -1, 1 is 0, 2 is +1 | 6 floats |
| Pendulum | `/gymnasium/pendulum-env` | `v1` | `float`, the torque, in [-2, 2] | 3 floats |
| LunarLander, discrete | `/gymnasium/lunar-lander-discrete-env` | `v3` | `int`, 0 to 3 | 8 floats |
| LunarLander, continuous | `/gymnasium/lunar-lander-continuous-env` | `v3` | `[main, lateral]` throttles, each in [-1, 1] | 8 floats |
| Random walk (GDRL) | `/gdrl/gym-walk-env` | | `int`: 0 west, 1 east | `int`, the state |
| Restaurant | `/restaurant-env` | | `int`: 0 wait for a large party, 1 seat the small party | `int`, hours left |

The version is the one made when a request gives none; the random walk and the restaurant have
only one. The Gymnasium environments are described in the
[Gymnasium documentation](https://gymnasium.farama.org/).

The options of make, with the defaults used when a request leaves them out:

| Environment | Options |
|---|---|
| FrozenLake | `map_name`: `"4x4"`, `is_slippery`: `true`, `max_episode_steps`: `500` |
| Taxi, CliffWalking | `max_episode_steps`: `500` |
| Blackjack | `natural`: `false`, `sab`: `false` |
| CartPole | none, but any option of `gymnasium.make`, such as `max_episode_steps`, is passed on |
| MountainCar, Acrobot | `max_episode_steps`: `200` |
| Pendulum | `g`: `10.0`, `max_episode_steps`: `200` |
| LunarLander | `gravity`: `-10.0`, `enable_wind`: `false`, `wind_power`: `15.0`, `turbulence_power`: `1.5`, and any other option of `LunarLander` |
| Random walk | `n_states`: `7`, `p_stay`: `0.0`, `p_backward`: `0.5` |
| Restaurant | `hours_left`: `4`, `large_party_prob`: `0.3`, `small_party_revenue`: `50.0`, `large_party_revenue`: `120.0` |

FrozenLake, Taxi, CliffWalking, Blackjack, MountainCar, Acrobot and Pendulum ignore other options;
the other environments reject options they do not take.

## Environment API

Every environment has these endpoints. The paths below are relative to the environment's prefix;
`{idx}` is the id that make returns.

| Method | Path | Success | Description |
|---|---|---|---|
| `POST` | `/make` | `201` | Make an environment |
| `POST` | `/{idx}/reset` | `202` | Start an episode |
| `POST` | `/{idx}/step` | `202` | Take an action |
| `POST` | `/{idx}/close` | `202` | Close the environment |
| `GET` | `/{idx}/is-alive` | `200` | Whether the environment exists |
| `GET` | `/copies` | `200` | How many environments are made |
| `GET` | `/action-space` | `200` | The actions; every environment except FrozenLake, Taxi and CliffWalking |
| `GET` | `/{idx}/dynamics` | `200` | The transitions; FrozenLake, Taxi, CliffWalking and the random walk |

### Make an environment

```commandline
POST /make
```

Request; both fields are optional:

```json
{"version": "v1", "options": {"max_episode_steps": 200}}
```

Response, `201`:

```json
{"message": "OK", "idx": "c3fb8164d1d441e09ae5d701f21e2d38"}
```

A version that does not exist, or an option that the environment rejects, gets `400` with the
reason.

### Reset the environment

```commandline
POST /{idx}/reset
```

Request; both fields are optional, and `seed` is `42` by default:

```json
{"seed": 42, "options": null}
```

`options` is passed on to the environment's `reset`. Response, `202`, a [time step](#the-time-step):

```json
{"time_step": {"step_type": 0, "reward": 0.0, "discount": 1.0,
               "observation": [0.0274, -0.0061, 0.0359, 0.0197], "info": {}}}
```

### Take an action

```commandline
POST /{idx}/step
```

Request, with an action of the type of the environment, see [Environments](#environments):

```json
{"action": 1}
```

Response, `202`, a [time step](#the-time-step):

```json
{"time_step": {"step_type": 1, "reward": 1.0, "discount": 1.0,
               "observation": [0.0273, 0.1885, 0.0363, -0.2614], "info": {"truncated": false}}}
```

An action that the environment does not have gets `400`:

```json
{"detail": {"message": "Action 7 not in [0, 1]"}}
```

### Close the environment

```commandline
POST /{idx}/close
```

Response, `202`:

```json
{"message": "OK"}
```

or, `400`, if there is no environment with the id:

```json
{"message": "FAILED"}
```

### Whether the environment exists

```commandline
GET /{idx}/is-alive
```

Response, `200`; `false` for an id that was never made or is closed:

```json
{"result": true}
```

### How many environments are made

```commandline
GET /copies
```

Response, `200`:

```json
{"copies": 1}
```

### The actions

```commandline
GET /action-space
```

Response, `200`, the actions and what they do:

```json
{"action_space": {"0": "Push cart to the left", "1": "Push cart to the right"}}
```

### The transitions

```commandline
GET /{idx}/dynamics?state_id=1&action_id=0
```

For the environments with a model, the transitions from state `state_id` with action `action_id`,
each `[probability, next state, reward, done]`. Response, `200`:

```json
{"dynamics": [[0.3333, 1, 0, false], [0.3333, 0, 0, false], [0.3333, 5, 0, true]]}
```

Without `action_id`, or with a negative one, the transitions of every action of the state, keyed by
the action:

```json
{"dynamics": {"0": [[0.3333, 1, 0, false], ...], "1": [...], "2": [...], "3": [...]}}
```

A state or an action that the environment does not have gets `400`.

### The time step

Reset and step return a time step:

| Field | Type | Description |
|---|---|---|
| `step_type` | `int` | `0` (FIRST) after a reset, `2` (LAST) when the episode ends, terminated or truncated, `1` (MID) otherwise |
| `reward` | `float` | The reward of the step; `0.0` after a reset |
| `discount` | `float` | Always `1.0` |
| `observation` | | The observation, of the type of the environment |
| `info` | `object` | The info of the environment; after a step, also `truncated` |

`info["truncated"]` is `true` when the episode was cut short, for example by `max_episode_steps`,
rather than ended by the environment. Some environments add their own keys: FrozenLake,
CliffWalking, Taxi and the random walk the `prob` of the transition, and Taxi the `action_mask` of
the actions that change its state:

```json
{"time_step": {"step_type": 0, "reward": 0.0, "discount": 1.0, "observation": 386,
               "info": {"prob": 1.0, "action_mask": [1, 1, 0, 1, 0, 0]}}}
```

### Errors

| Status | When | Body |
|---|---|---|
| `400` | No environment with the id, an action it does not have, a version or option it rejects, or the environment raised an error | `{"detail": {"message": "..."}}` |
| `400` | Close of an id that does not exist | `{"message": "FAILED"}` |
| `422` | A request body or query of the wrong shape, for example without `action` | FastAPI's validation errors, `{"detail": [...]}` |

For example:

```json
{"detail": {"message": "There is no CartPole environment c3fb...: NOT_ALIVE/NOT_CREATED. Call make first"}}
```

## Server information

| Method | Path | Response |
|---|---|---|
| `GET` | `/api/v1/api-info/version` | `200`, `{"version": "1.0.0", "api_version": "v1"}` |
| `GET` | `/api/v1/api-info/gymnasium` | `200`, `{"message": "Gymnasium found on server"}`; `500` without Gymnasium |
| `GET` | `/api/v1/api-info/gymnasium/envs` | `200`, `{"envs": ["FrozenLake-v1", "Taxi-v3", ...]}` |

## TensorBoard API

A program can write TensorBoard logs through the server, with these endpoints:

| Method | Path | Request | Success |
|---|---|---|---|
| `POST` | `/api/v1/tensorboard-api/init` | `{"log_dir_path": "runs/exp1"}`, and optionally `comment`, `filename_suffix`, `max_queue`, `flush_secs`, `purge_step` | `201`, `{"result": true}` |
| `POST` | `/api/v1/tensorboard-api/add-scalar` | `{"tag": "loss", "scalar_value": 0.5, "global_step": 10}`, and optionally `walltime`, `new_style`, `double_precision` | `201`, `{"result": true}` |
| `POST` | `/api/v1/tensorboard-api/add-scalars` | `{"main_tag": "losses", "tag_scalar_dict": {"actor": 0.5, "critic": 0.2}, "global_step": 10}`, and optionally `walltime` | `201`, `{"result": true}` |
| `POST` | `/api/v1/tensorboard-api/add-text` | `{"tag": "notes", "text_string": "...", "global_step": 10}`, and optionally `walltime` | `201`, `{"result": true}` |
| `POST` | `/api/v1/tensorboard-api/close` | none | `202`, `{"message": true}` |

The server has one log writer: call `init` first. A write before `init`, or one that fails, gets
`500`.

## Adding an environment

Every environment is described by an `EnvSpec`, in its module under `api/`: its prefix, default
version and options, its actions and whether it has a model. `api/core/env_router.py` builds its
endpoints from the spec. To add an environment, write its spec, add its router to `ENV_ROUTERS` in
`bitrlapp.py`, and add it to the tables of `tests/test_contract.py` and of this README.

## Contributing and releases

Pull requests are squash merged, so the title of a pull request becomes the commit on main. It
must be a conventional commit, for example `feat: add the Blackjack dynamics` or `fix(taxi): ...`;
a check on the pull request says whether it is. The CI runs the tests, and builds the Docker image
and checks that it serves the API.

[release-please](https://github.com/googleapis/release-please) keeps a release pull request open,
with the next version and its changelog, `CHANGELOG.md`. Merging it tags the release, `v1.2.3`,
creates the GitHub release, and publishes the Docker image of the release to the GitHub Container
Registry. Never change the version in `pyproject.toml` by hand.

The image of any release can also be published by hand, with the *Publish image* workflow and the
tag of the release.
