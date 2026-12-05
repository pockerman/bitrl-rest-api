from fastapi import APIRouter, status
from fastapi.responses import JSONResponse

from api.version import API_VERSION, __version__

api_info_router = APIRouter(prefix="/api-info", tags=["api-info"])

# The Gymnasium environments the API serves, with their default versions
GYMNASIUM_ENVS = ["FrozenLake-v1", "Taxi-v3", "CliffWalking-v1", "Blackjack-v1", "CartPole-v1",
                  "MountainCar-v0", "Acrobot-v1", "Pendulum-v1", "LunarLander-v3"]


@api_info_router.get("/version")
async def get_version() -> JSONResponse:
    """The version of the server, and the version of the API in its paths"""
    return JSONResponse(status_code=status.HTTP_200_OK,
                        content={"version": __version__, "api_version": API_VERSION})


@api_info_router.get("/gymnasium")
async def get_has_gymnasium() -> JSONResponse:
    try:
        import gymnasium  # noqa: F401
        return JSONResponse(status_code=status.HTTP_200_OK,
                            content={"message": "Gymnasium found on server"})
    except ModuleNotFoundError:
        return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            content={"message": "Gymnasium is not installed on the server"})


@api_info_router.get("/gymnasium/envs")
async def get_gymnasium_envs() -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_200_OK, content={"envs": GYMNASIUM_ENVS})
