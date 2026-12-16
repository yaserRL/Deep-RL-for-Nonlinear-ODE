import gymnasium as gym
import numpy as np
import random
import torch

def create_env(config):
    
    env = gym.make(config.train_env.env_name, **config.train_env.env_kwargs)
    eval_env = gym.make(config.eval_env.env_name, **config.eval_env.env_kwargs)
    if config.normalize_actions:
        env = gym.wrappers.RescaleAction(env)
        eval_env = gym.wrappers.RescaleAction(eval_env)
    return env, eval_env

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def flatten_dict(d):
    # Flatten a dictionary to a numpy array
    return np.concatenate([v for v in d.values()])