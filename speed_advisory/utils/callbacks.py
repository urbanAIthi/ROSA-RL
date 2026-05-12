import os
import numpy as np
import logging as logging

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import load_results
from stable_baselines3.common.results_plotter import ts2xy


class SaveOnBestTrainingRewardCallback(BaseCallback):
    """
    Callback for saving a model (the best so far) based on the training reward. 
    Additionally, the episodic rewards are saved when the training ends.
    :param check_freq: (int) Check frequency (in timesteps).
    :param log_dir: (str) Directory to save the model to.
    """
    def __init__(self, check_freq: int, log_dir: str, verbose: int = 1):
        super(SaveOnBestTrainingRewardCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.log_dir = log_dir
        self.save_path = os.path.join(log_dir, "best_model")
        self.best_mean_reward = -np.inf
        self.episode_rewards = []

    def _init_callback(self) -> None:
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)
    
    def _on_training_start(self) -> None:
        self.current_rewards = [0.0 for _ in range(self.training_env.num_envs)]

    def _on_step(self) -> bool:
        # Append the episodic reward to the list
        dones = self.locals.get("dones")
        rewards = self.locals.get("rewards")
        # Accumulate rewards and handle episode ends
        for env_idx, (done, reward) in enumerate(zip(dones, rewards)):
            self.current_rewards[env_idx] += reward
            if done:
                self.episode_rewards.append(self.current_rewards[env_idx])
                self.current_rewards[env_idx] = 0.0  # Reset current reward for the next episode

        if self.n_calls % self.check_freq == 0:
            # Retrieve training reward
            x, y = ts2xy(load_results(self.log_dir), "timesteps")
            if len(x) > 0:
                # Mean training reward over the last 100 episodes
                mean_reward = np.mean(y[-100:])
                if self.verbose >= 1:
                    log.info(f'Best mean reward: {self.best_mean_reward:.2f} - Last mean reward per episode: {mean_reward:.2f} at step {self.num_timesteps}')

                # New best model, you could save the agent here
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    # Example for saving best model
                    if self.verbose >= 1:
                        log.info(f"Saving new best model to {self.save_path}")
                    self.model.save(self.save_path)
        return True
    
    def _on_training_end(self) -> None:
        # Save the rewards to a file when training ends
        final_rewards = np.array(self.episode_rewards)
        np.save(os.path.join(self.log_dir, "episode_rewards.npy"), final_rewards)


if __name__ == "__main__":
    print("Can not execute as main module")
    exit()
else:
    log = logging.getLogger("__main__." + __name__)