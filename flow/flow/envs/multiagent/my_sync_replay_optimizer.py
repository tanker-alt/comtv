from ray.rllib.optimizers.sync_replay_optimizer import SyncReplayOptimizer
from .my_replaybuffer import MyReplayBuffer

class MySyncReplayOptimizer(SyncReplayOptimizer):
    def _init(self, workers, config):
        super()._init(workers, config)
        self.replay_buffer = MyReplayBuffer(config["buffer_size"])

    