from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv
import hydra

class RecurrentPPOAgent:
    def __init__(self, config, env):
        self.env = DummyVecEnv([lambda: env])
        self.model = RecurrentPPO(env=env, **config.model)

    def train(self, total_timesteps=10000):
        self.model.learn(total_timesteps=total_timesteps)

    def save(self, model_path):
        self.model.save(model_path)
            
    def load(self, model_path):
        self.model = RecurrentPPO.load(model_path)
    
    def predict(self, current_state):
        action, _ = self.model.predict(current_state, deterministic=True)
        return action

    
