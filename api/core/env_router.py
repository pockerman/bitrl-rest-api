"""The REST API of an environment, built from its EnvSpec.

Every environment has the same endpoints under its prefix:

    GET  /copies           the number of environments made
    GET  /action-space     the actions, if the environment describes them
    POST /make             make an environment: 201, {"message": "OK", "idx": idx}
    GET  /{idx}/is-alive   {"result": bool}
    POST /{idx}/reset      202, {"time_step": ...}
    POST /{idx}/step       202, {"time_step": ...}
    POST /{idx}/close      202, {"message": "OK"}; 400, {"message": "FAILED"} if there is none
    GET  /{idx}/dynamics   the transitions of a state, for the environments that have them

A time step is {"step_type", "reward", "discount", "observation", "info"}; its step_type is 0 after
a reset, 2 when the episode ends, terminated or truncated, and 1 otherwise. info["truncated"] says
whether a step was truncated.
"""
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, Optional, Union

import gymnasium as gym
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel

from api.api_config import Config, get_api_config
from api.core.env_manager import EnvManager, EnvNotFoundError
from api.core.jsonable import to_jsonable
from api.utils.get_env_dynamics_request_model import GetEnvDynamicsRequestModel
from api.utils.get_env_dynamics_response_model import GetEnvDynamicsResponseModel
from api.utils.info_response_model import InfoResponseModel
from api.utils.make_env_request_model import MakeEnvRequestModel
from api.utils.make_env_response_model import MakeEnvResponseModel
from api.utils.reset_request_model import ResetEnvRequestModel
from api.utils.spaces.actions import DiscreteAction
from api.utils.time_step_response import TimeStep, TimeStepResponse, TimeStepType


@dataclass(frozen=True)
class EnvSpec:
    """What makes one environment different from another."""

    # The id of the environment without its version, e.g. "CartPole"
    name: str

    # Where its endpoints are, under the API's base url, e.g. "/gymnasium/cart-pole-env"
    prefix: str

    # The version made when the client gives none, e.g. "v1"
    default_version: str

    # The options of make when the client gives none; the client's options override them
    default_options: dict = field(default_factory=dict)

    # The options passed on to the factory; None passes them all
    make_options: Optional[tuple[str, ...]] = None

    # Options always passed to the factory, whatever the client asks
    fixed_options: dict = field(default_factory=dict)

    # Makes an environment from its id, "<name>-<version>", and the options
    factory: Callable[..., Any] = gym.make

    # The body of a step request
    action_model: type[BaseModel] = DiscreteAction

    # The actions, for GET /action-space. With DiscreteAction, a dict also rejects the others
    action_space: Optional[Union[dict, list]] = None

    # Returns why an action is not valid, or None if it is
    check_action: Optional[Callable[[Any], Optional[str]]] = None

    # Turns the action of the request into the one the environment takes
    to_env_action: Callable[[Any], Any] = lambda action: action

    # Whether the environment has a model, env.unwrapped.P, served at GET /{idx}/dynamics
    has_dynamics: bool = False

    @property
    def tag(self) -> str:
        return self.prefix.strip("/").split("/")[-1]


def _bad_request(message: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"message": message})


def _not_found(spec: EnvSpec, idx: str) -> HTTPException:
    return _bad_request(f"There is no {spec.name} environment {idx}: NOT_ALIVE/NOT_CREATED. "
                        "Call make first")


def _time_step(step_type: TimeStepType, observation: Any, reward: Any, info: Any) -> dict:
    step = TimeStep(step_type=step_type, observation=to_jsonable(observation),
                    reward=to_jsonable(reward), discount=1.0, info=to_jsonable(info or {}))
    return {"time_step": to_jsonable(step.model_dump())}


def _action_error(spec: EnvSpec, action: Any) -> Optional[str]:
    if (spec.action_model is DiscreteAction and isinstance(spec.action_space, dict)
            and action not in spec.action_space):
        return f"Action {action} not in {list(spec.action_space.keys())}"
    if spec.check_action is not None:
        return spec.check_action(action)
    return None


def build_env_router(spec: EnvSpec, manager: Optional[EnvManager] = None) -> APIRouter:
    """The router of the environment of spec. Its environments are kept by manager, a new one if
    it is not given."""
    manager = manager or EnvManager(spec.factory)
    router = APIRouter(prefix=spec.prefix, tags=[spec.tag])
    router.manager = manager  # for the tests and the API info
    ConfigDep = Annotated[Config, Depends(get_api_config)]
    ActionModel = spec.action_model

    @router.get("/copies")
    async def get_n_copies() -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_200_OK, content={"copies": len(manager)})

    if spec.action_space is not None:
        @router.get("/action-space")
        async def get_action_space() -> JSONResponse:
            return JSONResponse(status_code=status.HTTP_200_OK,
                                content={"action_space": to_jsonable(spec.action_space)})

    @router.get("/{idx}/is-alive")
    async def get_is_alive(idx: str) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_200_OK,
                            content={"result": manager.is_alive(idx)})

    @router.post("/{idx}/close", status_code=status.HTTP_202_ACCEPTED,
                 response_model=InfoResponseModel)
    async def close(idx: str, api_config: ConfigDep) -> JSONResponse:
        if await manager.close(idx):
            if api_config.LOG_INFO:
                logger.info(f"Closed environment {spec.name} {idx}")
            return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content={"message": "OK"})
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST,
                            content={"message": "FAILED"})

    @router.post("/make", status_code=status.HTTP_201_CREATED,
                 response_model=MakeEnvResponseModel)
    async def make(request: MakeEnvRequestModel, api_config: ConfigDep) -> JSONResponse:
        env_id = f"{spec.name}-{request.version or spec.default_version}"
        options = spec.default_options | (request.options or {})
        if spec.make_options is not None:
            options = {key: value for key, value in options.items()
                       if key in spec.make_options}
        options |= spec.fixed_options

        try:
            idx = await manager.make(env_id, **options)
        except Exception as error:
            logger.opt(exception=error).warning(f"Could not make {env_id} with {options}")
            raise _bad_request(f"Could not make {env_id} with options {options}: {error}")

        if api_config.LOG_INFO:
            logger.info(f"Made environment {env_id} {idx}")
        return JSONResponse(status_code=status.HTTP_201_CREATED,
                            content={"message": "OK", "idx": idx})

    @router.post("/{idx}/reset", status_code=status.HTTP_202_ACCEPTED,
                 response_model=TimeStepResponse)
    async def reset(idx: str, request: ResetEnvRequestModel, api_config: ConfigDep) -> JSONResponse:
        try:
            result = await manager.reset(idx, seed=request.seed, options=request.options)
        except EnvNotFoundError:
            raise _not_found(spec, idx)
        except Exception as error:
            logger.opt(exception=error).warning(f"Could not reset {spec.name} {idx}")
            raise _bad_request(f"Could not reset {spec.name} {idx}: {error}")

        if api_config.LOG_INFO:
            logger.info(f"Reset environment {spec.name} {idx}")
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED,
                            content=_time_step(TimeStepType.FIRST, result.observation, 0.0,
                                               result.info))

    @router.post("/{idx}/step", status_code=status.HTTP_202_ACCEPTED,
                 response_model=TimeStepResponse)
    async def step(idx: str, action: ActionModel, api_config: ConfigDep) -> JSONResponse:
        if idx not in manager:
            raise _not_found(spec, idx)
        error = _action_error(spec, action.action)
        if error is not None:
            raise _bad_request(error)

        try:
            result = await manager.step(idx, spec.to_env_action(action.action))
        except EnvNotFoundError:
            raise _not_found(spec, idx)
        except Exception as error:
            logger.opt(exception=error).warning(f"Could not step {spec.name} {idx}")
            raise _bad_request(f"Could not step {spec.name} {idx} with {action.action}: {error}")

        step_type = (TimeStepType.LAST if result.terminated or result.truncated
                     else TimeStepType.MID)
        info = dict(result.info or {})
        info["truncated"] = bool(result.truncated)
        if api_config.LOG_INFO:
            logger.info(f"Step in environment {spec.name} {idx}")
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED,
                            content=_time_step(step_type, result.observation, result.reward, info))

    if spec.has_dynamics:
        @router.get("/{idx}/dynamics", response_model=GetEnvDynamicsResponseModel)
        async def get_dynamics(idx: str,
                               request: Annotated[GetEnvDynamicsRequestModel, Query()],
                               api_config: ConfigDep) -> JSONResponse:
            try:
                model = manager.get(idx).unwrapped.P
            except EnvNotFoundError:
                raise _not_found(spec, idx)

            try:
                dynamics = model[request.state_id]
                if request.action_id is not None and request.action_id >= 0:
                    dynamics = dynamics[request.action_id]
            except (KeyError, IndexError):
                raise _bad_request(f"{spec.name} has no state {request.state_id} "
                                   f"or action {request.action_id}")

            if api_config.LOG_INFO:
                logger.info(f"Dynamics of {spec.name} {idx} for state {request.state_id} "
                            f"and action {request.action_id}")
            return JSONResponse(status_code=status.HTTP_200_OK,
                                content={"dynamics": to_jsonable(dynamics)})

    return router
