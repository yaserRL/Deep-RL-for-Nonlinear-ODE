from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3 import SAC
import hydra

class SACAgent:
    def __init__(self, config, env):
        self.env = DummyVecEnv([lambda: env])
        self.model = SAC(env=env, **config.model)

    def train(self, total_timesteps=10000):
        self.model.learn(total_timesteps=total_timesteps)

    def save(self, model_path):
        self.model.save(model_path)
            
    def load(self, model_path):
        self.model = SAC.load(model_path)
    
    def predict(self, current_state):
        action, _ = self.model.predict(current_state, deterministic=True)
        return action

    
