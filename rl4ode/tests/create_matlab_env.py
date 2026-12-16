from rl4ode.envs.snls import SNLSOptEnv
import gymnasium as gym

def main():
    env = SNLSOptEnv(log_scale=True, task_name="Dream6")
    # env = SNLSOptEnv(log_scale=True)
    rewards = 0
    obs, info = env.reset()
    for _ in range(1000):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        rewards += reward
        print(info)
        if terminated or truncated:
            obs, info = env.reset()
    print(f"Total rewards: {rewards}")
    env.close()

if __name__ == "__main__":
    main()
