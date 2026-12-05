# bitrl-envs-api

API for reinforcement learning environments. Each environment exposes a Gymnasium like interface.
The API is based on <a href="https://fastapi.tiangolo.com/">FastAPI</a>. You can launch a server using the ```entrypoint.sh``` script.
Alternatively, you can use Docker. You can find examples with C++ at: <a href="https://github.com/pockerman/bitrl">bitrl</a>

The available endpoints are described below.

## Environments

All the endpoints are under `/api`, and each environment under its own prefix:

| Environment | Prefix | Dynamics |
|---|---|---|
| FrozenLake | `/gymnasium/frozen-lake-env` | yes |
| Taxi | `/gymnasium/taxi-env` | yes |
| CliffWalking | `/gymnasium/cliff-walking-env` | yes |
| Blackjack | `/gymnasium/black-jack-env` | |
| CartPole | `/gymnasium/cart-pole-env` | |
| MountainCar | `/gymnasium/mountain-car-env` | |
| Acrobot | `/gymnasium/acrobot-env` | |
| Acrobot, vector | `/gymnasium/acrobot-env/v` | |
| Pendulum | `/gymnasium/pendulum-env` | |
| LunarLander, discrete actions | `/gymnasium/lunar-lander-discrete-env` | |
| LunarLander, continuous actions | `/gymnasium/lunar-lander-continuous-env` | |
| Random walk (GDRL) | `/gdrl/gym-walk-env` | yes |
| Restaurant | `/restaurant-env` | |

Every environment is described by an `EnvSpec`, in its module under `api/`, and gets its endpoints
from `api/core/env_router.py`. To add an environment, write its spec and add its router to
`ENV_ROUTERS` in `bitrlapp.py`.

A request that the server cannot serve, for an environment that does not exist, an action that is
not valid or a version that Gymnasium does not have, gets `400` with `{"detail": {"message": ...}}`.

## Environment API

### Query liveness

```commandline
GET /{idx}/is-alive
```

**Description:** Returns true if the environment with the given id is alive on the server. The response format is

```commandline
{"result": is_alive_}
```

### Close the environment

```commandline
POST /{idx}/close
```

**Description:** Closes the environment with the given id. The response format on successful op is:

```commandline
{"message": "OK"}
```

returns 

```commandline
{"message": "FAILED"}
```

with status `400` if there is no environment with the id.

### Create a new environment

```commandline
POST /make
```

**Description:** Creates a new environment, with status `201`. Response format:

```commandline
{"message": "OK", "idx": "idx"}
```
#### Payload:
```commandline
{
 "version": "version",
 "options": json
}
```

### Reset the environment

```commandline
POST /{idx}/reset
```

**Description:** Reset the environment with the given id, with status `202`. Response format:

```commandline
{"time_step": step}
```

where _step_ has the following structure:

```commandline
class TimeStep(BaseModel, Generic[_Reward, _Discount, _Observation]):
    step_type: TimeStepType = Field(title="step_type")
    reward: Optional[_Reward] = Field(title="reward")
    discount: Optional[_Discount] = Field(title="discount")
    observation: _Observation = Field(title="observation")
    info: dict = Field(title="info")

    def first(self) -> bool:
        return self.step_type == TimeStepType.FIRST

    def mid(self) -> bool:
        return self.step_type == TimeStepType.MID

    def last(self) -> bool:
        return self.step_type == TimeStepType.LAST

    @property
    def done(self) -> bool:
        return self.last()
```

_step_type_ is `0` (FIRST) after a reset, `2` (LAST) when the episode ends, terminated or
truncated, and `1` (MID) otherwise. After a step, `info["truncated"]` says whether the episode was
truncated, for example by its time limit.
#### Payload:
```commandline
{
seed: int = 42,
options: dict[str, Any] = {}
}
```

### Step in the environment

```commandline
POST /{idx}/step
```

**Description:** Step in the environment with the given id, with status `202`. Response format:

```commandline
{"time_step": step}
```

#### Payload:

```commandline
 action: Any
```

where _action_ is the admissible action to be executed on the environment.

### Query the dynamics

```commandline
GET /{idx}/dynamics?state_id=s&action_id=a
```

**Description:** For the environments with a model: the transitions from state _s_ with action
_a_, a list of `[probability, next_state, reward, done]`. Without _action_id_, the transitions of
every action of the state, keyed by the action. Response format:

```commandline
{"dynamics": transitions}
```

### Vector environments

The vector Acrobot steps `num_envs` copies together. It has the same endpoints, with
`{"options": {"num_envs": n}}` for make, one action for each copy in a step, `{"action": [a0, a1,
...]}`, and a time step with one entry for each copy:

```commandline
{"time_step": {"step_types": [...], "rewards": [...], "discounts": [...],
               "observations": [...], "infos": [...]}}
```

A copy whose episode has ended is reset by its next step.

### Query number of copies

```commandline
GET /copies
```

**Description:** Query the number of copies available for a specific environment. Response format:

```commandline
{"copies": len(manager)}
```

## Tensorboard API

There is also a limited API for Tensorboard:

```commandline
POST /init
POST /close
POST /add-text
POST /add-scalar
POST /add-scalars
```


## Installation

To run the server locally with [uv](https://docs.astral.sh/uv/):

```commandline
uv sync
uv run --no-sync python -m fastapi run main.py --host 0.0.0.0 --port 8001
```

and the tests:

```commandline
uv run pytest
```

With Docker:

```commandline
docker build -t bitrl-rest-api:v1 .
docker run -p 8001:8001 bitrl-rest-api:v1
```

You can access the API documentation at http://0.0.0.0:8001/docs

There is also a pre-built Docker image at: https://hub.docker.com/repository/docker/alexgiavaras/bitrl-rest-api/general






