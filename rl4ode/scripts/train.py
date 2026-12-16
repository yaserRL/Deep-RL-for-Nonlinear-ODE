import rl4ode.utils as utils
import os
from rl4ode.agent import RecurrentPPOAgent, SACAgent
import hydra
from omegaconf import DictConfig
from rl4ode.envs.snls import SNLSOptEnv

@hydra.main(config_path="config", config_name="main")
def main(cfg: DictConfig):
    # Set seed
    utils.set_seed(cfg.seed)
    # env, _ = utils.create_env(cfg.env)
    env = SNLSOptEnv(log_scale=True, task_name=cfg.env.task_name)
    # callback = hydra.utils.instantiate(cfg.callback)
    agent = RecurrentPPOAgent(cfg.algorithm, env=env)
    agent.train(total_timesteps=cfg.total_timesteps)
    agent.save(os.path.join(os.getcwd(), "model.zip"))

if __name__ == "__main__":
    main()