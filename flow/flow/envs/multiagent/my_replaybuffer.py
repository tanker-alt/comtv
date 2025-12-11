from ray.rllib.optimizers.replay_buffer import ReplayBuffer
import random
import numpy as np

class MyReplayBuffer(ReplayBuffer):
    def add(self, obs_t, action, reward, obs_tp1, done, extra_info=None):
        self._storage.append((obs_t, action, reward, obs_tp1, done, extra_info))
    def sample(self, batch_size):
        batch = random.sample(self._storage, batch_size)
        obs, actions, rewards, next_obs, dones, extra = zip(*batch)
        return {
            "obs": np.array(obs),
            "actions": np.array(actions),
            "rewards": np.array(rewards),
            "new_obs": np.array(next_obs),
            "dones": np.array(dones),
            "extra_info": list(extra),
        }