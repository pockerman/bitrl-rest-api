"""Acrobot as a vector environment: num_envs copies stepped together.

See https://gymnasium.farama.org/environments/classic_control/acrobot/ and
https://gymnasium.farama.org/api/vector/sync_vector_env/

The endpoints are those of the other environments, see api.core.env_router, with one action for
each copy in a step, and a vector time step: {"step_types", "rewards", "discounts",
"observations", "infos"}, one entry for each copy. A copy whose episode ends is reset by its next
step, Gymnasium's autoreset.
"""
from typing import Annotated, Any

import gymnasium as gym
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from loguru import logger

from api.api_config import Config, get_api_config
from api.core.env_manager import EnvManager, EnvNotFoundError
from api.core.jsonable import to_jsonable
from api.gymnasium_envs.classic_control.acrobot_env_api import ACTIONS_SPACE
from api.utils.make_env_request_model import MakeEnvRequestModel
from api.utils.reset_request_model import ResetEnvRequestModel
from api.utils.spaces.actions import DiscreteVectorAction
from api.utils.time_step_response import TimeStepType, TimeStepV

ENV_NAME = "Acrobot"
DEFAULT_VERSION = "v1"
DEFAULT_NUM_ENVS = 2
VECTORIZATION_MODE = "sync"

acrobot_v_router = APIRouter(prefix="/gymnasium/acrobot-env/v", tags=["acrobot-vector-env"])
manager = EnvManager(lambda env_id, num_envs: gym.make_vec(
    id=env_id, num_envs=num_envs, vectorization_mode=VECTORIZATION_MODE))
acrobot_v_router.manager = manager

ConfigDep = Annotated[Config, Depends(get_api_config)]


def _bad_request(message: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"message": message})


def _not_found(idx: str) -> HTTPException:
    return _bad_request(f"There is no {ENV_NAME} vector environment {idx}: "
                        "NOT_ALIVE/NOT_CREATED. Call make first")


def _infos(infos: dict, n: int) -> list[dict]:
    """The infos of a vector environment, a dict of arrays with a mask "_key" for each key, as
    one dict for each copy"""
    per_copy = [{} for _ in range(n)]
    for key, values in infos.items():
        if key.startswith("_"):
            continue
        mask = infos.get(f"_{key}", np.ones(n, dtype=bool))
        for i in range(n):
            if mask[i]:
                per_copy[i][key] = to_jsonable(values[i])
    return per_copy


def _time_step(step_types: list[TimeStepType], observations: Any, rewards: list[float],
               infos: list[dict]) -> dict:
    step = TimeStepV(step_types=step_types, rewards=rewards,
                     discounts=[1.0] * len(step_types),
                     observations=to_jsonable(observations), infos=infos)
    return {"time_step": to_jsonable(step.model_dump())}


@acrobot_v_router.get("/copies")
async def get_n_copies() -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_200_OK, content={"copies": len(manager)})


@acrobot_v_router.get("/action-space")
async def get_action_space() -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_200_OK,
                        content={"action_space": to_jsonable(ACTIONS_SPACE)})


@acrobot_v_router.get("/vec-mode")
async def get_vector_mode() -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_200_OK,
                        content={"vector_mode": VECTORIZATION_MODE})


@acrobot_v_router.get("/{idx}/is-alive")
async def get_is_alive(idx: str) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_200_OK, content={"result": manager.is_alive(idx)})


@acrobot_v_router.post("/{idx}/close", status_code=status.HTTP_202_ACCEPTED)
async def close(idx: str) -> JSONResponse:
    if await manager.close(idx):
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content={"message": "OK"})
    return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"message": "FAILED"})


@acrobot_v_router.post("/make", status_code=status.HTTP_201_CREATED)
async def make(request: MakeEnvRequestModel, api_config: ConfigDep) -> JSONResponse:
    env_id = f"{ENV_NAME}-{request.version or DEFAULT_VERSION}"
    num_envs = int((request.options or {}).get("num_envs", DEFAULT_NUM_ENVS))
    if num_envs < 1:
        raise _bad_request(f"num_envs must be positive, not {num_envs}")
    try:
        idx = await manager.make(env_id, num_envs=num_envs)
    except Exception as error:
        logger.opt(exception=error).warning(f"Could not make {env_id}")
        raise _bad_request(f"Could not make {env_id}: {error}")

    if api_config.LOG_INFO:
        logger.info(f"Made vector environment {env_id} {idx} with {num_envs} copies")
    return JSONResponse(status_code=status.HTTP_201_CREATED,
                        content={"message": "OK", "idx": idx, "vector_mode": VECTORIZATION_MODE,
                                 "num_envs": num_envs})


@acrobot_v_router.post("/{idx}/reset", status_code=status.HTTP_202_ACCEPTED)
async def reset(idx: str, request: ResetEnvRequestModel, api_config: ConfigDep) -> JSONResponse:
    try:
        n = manager.get(idx).num_envs
        result = await manager.reset(idx, seed=request.seed, options=request.options or None)
    except EnvNotFoundError:
        raise _not_found(idx)
    except Exception as error:
        raise _bad_request(f"Could not reset {ENV_NAME} {idx}: {error}")

    if api_config.LOG_INFO:
        logger.info(f"Reset vector environment {ENV_NAME} {idx}")
    return JSONResponse(status_code=status.HTTP_202_ACCEPTED,
                        content=_time_step([TimeStepType.FIRST] * n, result.observation,
                                           [0.0] * n, _infos(result.info, n)))


@acrobot_v_router.post("/{idx}/step", status_code=status.HTTP_202_ACCEPTED)
async def step(idx: str, action: DiscreteVectorAction, api_config: ConfigDep) -> JSONResponse:
    try:
        n = manager.get(idx).num_envs
    except EnvNotFoundError:
        raise _not_found(idx)
    actions = action.action
    if len(actions) != n:
        raise _bad_request(f"{len(actions)} actions for {n} environments")
    for a in actions:
        if a not in ACTIONS_SPACE:
            raise _bad_request(f"Action {a} not in {list(ACTIONS_SPACE.keys())}")

    try:
        result = await manager.step(idx, np.asarray(actions))
    except Exception as error:
        raise _bad_request(f"Could not step {ENV_NAME} {idx}: {error}")

    done = np.logical_or(result.terminated, result.truncated)
    step_types = [TimeStepType.LAST if d else TimeStepType.MID for d in done]
    infos = _infos(result.info, n)
    for i in range(n):
        infos[i]["truncated"] = bool(result.truncated[i])

    if api_config.LOG_INFO:
        logger.info(f"Step in vector environment {ENV_NAME} {idx}")
    return JSONResponse(status_code=status.HTTP_202_ACCEPTED,
                        content=_time_step(step_types, result.observation,
                                           to_jsonable(result.reward), infos))
