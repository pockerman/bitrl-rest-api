from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from api.api_config import get_api_config
from api.version import BASE_URL, __version__
from api.gym_pybullet_drones_env.quadrotor_sim_env_api import FOUND_GYM_PYBULLET
from api.gym_walk_env.gym_walk_env_api import gym_walk_env_router
from api.gymnasium_envs.box2d.lunar_lander_env_continuous_api import lunar_lander_continuous_router
from api.gymnasium_envs.box2d.lunar_lander_env_discrete_api import lunar_lander_discrete_router
from api.gymnasium_envs.classic_control.acrobot_env_api import acrobot_router
from api.gymnasium_envs.classic_control.cart_pole_env_api import cart_pole_router
from api.gymnasium_envs.classic_control.mountain_car_env_api import mountain_car_router
from api.gymnasium_envs.classic_control.pendulum_env_api import pendulum_router
from api.gymnasium_envs.toy_text.black_jack_env_api import black_jack_router
from api.gymnasium_envs.toy_text.cliffwalking_env_api import cliff_walking_router
from api.gymnasium_envs.toy_text.frozenlake_env_api import frozenlake_router
from api.gymnasium_envs.toy_text.taxi_env_api import taxi_router
from api.restaurant_env.restaurant_env_api import restaurant_env_router
from api.torchboard_api.routes import tensorboard_api_router
from api_info import api_info_router

if FOUND_GYM_PYBULLET:
    from api.gym_pybullet_drones_env.quadrotor_sim_env_api import quadrotor_sim_router

CONFIG = get_api_config()

# The routers of the environments, all under BASE_URL, /api/v1
ENV_ROUTERS = [
    frozenlake_router,
    taxi_router,
    cliff_walking_router,
    black_jack_router,
    cart_pole_router,
    mountain_car_router,
    pendulum_router,
    acrobot_router,
    lunar_lander_discrete_router,
    lunar_lander_continuous_router,
    gym_walk_env_router,
    restaurant_env_router,
]
if FOUND_GYM_PYBULLET:
    ENV_ROUTERS.append(quadrotor_sim_router)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting bitrl-rest-api {__version__}, at {BASE_URL}")
    yield
    logger.info("Stopping API...")


app = FastAPI(title=CONFIG.API_TITLE, version=__version__, debug=CONFIG.DEBUG, lifespan=lifespan)

# CORS handling: https://fastapi.tiangolo.com/tutorial/cors/
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_info_router, prefix=BASE_URL)
for router in ENV_ROUTERS:
    app.include_router(router, prefix=BASE_URL)
app.include_router(tensorboard_api_router, prefix=BASE_URL)
