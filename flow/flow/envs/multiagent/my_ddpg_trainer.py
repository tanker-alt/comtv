import ast
import re
import ray
from ray.rllib.agents.ddpg.ddpg import DDPGTrainer
from .my_sync_replay_optimizer import MySyncReplayOptimizer
import tensorflow as tf
import numpy as np
import os
import json
# class TrafficLightPrompts:
#     """每个红绿灯的可学习 Prompt 参数"""
    
#     def __init__(self, num_traffic_lights, prompt_dim=8, sess=None):
#         """初始化红绿灯提示符
        
#         Args:
#             num_traffic_lights (int): 红绿灯数量
#             prompt_dim (int): 提示符维度
#             sess (tf.Session): TensorFlow会话
#         """
#         self.num_traffic_lights = num_traffic_lights
#         self.prompt_dim = prompt_dim
#         self.sess = sess
#         import tensorflow as tf
#         # 确保在正确的图中创建变量
#         with tf.variable_scope("tl_prompts", reuse=tf.AUTO_REUSE):
#             self.prompts = tf.get_variable(
#                 "prompt_parameters",
#                 shape=[num_traffic_lights, prompt_dim],
#                 initializer=tf.random_normal_initializer(mean=0.0, stddev=0.1),
#                 trainable=True
#             )
    
#     def get_prompt(self, tl_id):
#         """获取指定红绿灯的提示符
        
#         Args:
#             tl_id (str): 红绿灯ID，例如'center0'
            
#         Returns:
#             np.ndarray: 提示符参数
#         """
#         # 从ID中提取索引
#         try:
#             index = int(tl_id.split("center")[1])
#             if self.sess:
#                 return self.sess.run(self.prompts[index])
#         except:
#             # 如果提取失败，返回零向量
#             return np.zeros(self.prompt_dim)
            
#         return self.prompts[index]
        
#     def get_variables(self):
#         """获取所有可训练变量"""
#         return [self.prompts]

class MyDDPGTrainer(DDPGTrainer):
    def __init__(self, config=None, env=None, logger_creator=None):
        """显式 __init__ 保证父类初始化创建 self.workers。
        RLlib 旧版本有时通过 Trainer.__init__ -> self._init(config, env_creator)。
        我们仍复用父类流程，然后在 _post_init 里再做自定义。"""
        super().__init__(config=config, env=env, logger_creator=logger_creator)

    # def _init(self, config, env_creator):
    #     """初始化DDPG训练器"""
    #     # 处理环境注册问题
    #     if "env" in config and isinstance(config["env"], str):
    #         import gym
    #         from gym.envs.registration import registry
    #         env_name = config["env"]
            
    #         # 检查环境是否已注册并清除
    #         if env_name in registry.env_specs:
    #             print(f"正在删除已注册环境: {env_name}")
    #             del registry.env_specs[env_name]
    
    #     # 调用父类 _init 创建 workers/policies
    #     super()._init(config, env_creator)
        
    #     # 使用gym.make而不是env_creator来避免重新注册
    #     if "env" in config and isinstance(config["env"], str):
    #         import gym
    #         env = gym.make(config["env"])
    #     else:
    #         env = env_creator(self.config["env_config"])
        
        # # 创建红绿灯 prompts
        # num_traffic_lights = len(env.k.traffic_light.get_ids())
        
        # # 获取已存在的会话 (需要确保 policy 已创建)
        # import tensorflow as tf
        # try:
        #     self.sess = self.get_policy("tl_0")._sess
        # except Exception as e:
        #     print(f"⚠️ 无法获取 tl_0 policy 会话: {e}")
        #     return  # 失败则不再继续初始化 prompts，稍后在 _train 再补齐
        # if "initial_tl_weights" in config["env_config"]:
        #     tl_weights = config["env_config"]["initial_tl_weights"]

        #     # import numpy as np
        #     # def parse_weight_dict(weight_dict, reference_weights=None):
        #     #     parsed = {}
        #     #     for k, v in weight_dict.items():
        #     #         try:
        #     #             if isinstance(v, str):
        #     #                 # 清洗换行，确保逗号隔开（简单粗暴版本）
        #     #                 cleaned = re.sub(r'\s+', ',', v.strip().strip("[]"))
        #     #                 # 尝试解析成 list of lists（即二维）
        #     #                 list_val = ast.literal_eval('[' + cleaned + ']')
        #     #                 arr = np.array(list_val, dtype=np.float32)
        #     #             elif isinstance(v, list):
        #     #                 arr = np.array(v, dtype=np.float32)
        #     #             elif isinstance(v, np.ndarray):
        #     #                 arr = v.astype(np.float32)
        #     #             else:
        #     #                 raise ValueError("Unsupported type")

        #     #             # reshape if needed
        #     #             if reference_weights and k in reference_weights:
        #     #                 target_shape = reference_weights[k].shape
        #     #                 if arr.size == np.prod(target_shape):
        #     #                     arr = arr.reshape(target_shape)
        #     #                 else:
        #     #                     raise ValueError(f"[Error] Shape mismatch at key: {k}, expected {target_shape}, got {arr.shape}")
        #     #             parsed[k] = arr

        #     #         except Exception as e:
        #     #             print(f"[Warning] Failed to parse key {k}: {e}")
        #     #     return parsed
        #     if (isinstance(tl_weights, dict) and all(isinstance(v, np.ndarray) for v in tl_weights.values())):
        #         # tl_weights = parse_weight_dict(tl_weights)
        #         self.get_policy("tl_0").set_weights(tl_weights)
        #         print("✅ 初始化 tl_0 权重完成")
        # # 使用正确的图和会话创建prompts
        # with self.sess.graph.as_default():
        #     # 创建变量
        #     with tf.variable_scope("tl_prompts_scope", reuse=tf.AUTO_REUSE):
        #         # 初始化Prompts类
        #         self.tl_prompts = TrafficLightPrompts(
        #             num_traffic_lights, 
        #             prompt_dim=8, 
        #             sess=self.sess
        #         )
                
        #     # 初始化只在tl_prompts_scope中创建的变量
        #     uninit_vars = []
        #     for var in tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope="tl_prompts_scope"):
        #         try:
        #             self.sess.run(var.initializer)
        #         except:
        #             uninit_vars.append(var)
            
        #     if uninit_vars:
        #         self.sess.run(tf.variables_initializer(uninit_vars))
    
        # # 将prompts传递给环境
        # env.set_prompts(self.tl_prompts)
    
    def _make_optimizer(self):
        """使用自定义优化器"""
        return MySyncReplayOptimizer(self.workers, self.config)
    
    # def _train(self):
    #     # 1. 正常策略训练
    #     train_results = super()._train()

    #     # 2. VAE更新（假设环境实例有vae对象）
    #     # 获取本地worker的环境实例
    #     envs = self.workers.local_worker().foreach_env(lambda e: e)
    #     for env in envs:
    #         if hasattr(env, "vae") and env.vae is not None:
    #             vae_loss = env.vae.compute_vae_loss(update=True)
    #             # 可以把vae_loss加到train_results里
    #             train_results["vae_loss"] = float(vae_loss.detach().cpu().numpy()) if vae_loss is not None else None

    #     return train_results
    
    def save_checkpoint(self, checkpoint_dir):
        # 保存基本检查点
        checkpoint_path = super().save_checkpoint(checkpoint_dir)
        # 额外保存 prompts
        if checkpoint_path and hasattr(self, 'tl_prompts') and hasattr(self.tl_prompts, 'prompts'):
            prompt_path = checkpoint_path + "_prompts.npy"
            prompts_value = self.sess.run(self.tl_prompts.prompts)
            np.save(prompt_path, prompts_value)
            print(f"保存红绿灯 prompts 到 {prompt_path}")
        
        return checkpoint_path
    
    def load_checkpoint(self, checkpoint_path):
        # 加载基本检查点
        success = self.restore(checkpoint_path)
        if "initial_tl_weights" in self.config["env_config"]:
            tl_weights = self.config["env_config"]["initial_tl_weights"]
            self.get_policy("tl_0").set_weights(tl_weights)
            print("✅ 初始化 tl_0 权重完成")
        # 加载 prompts
        if success and hasattr(self, 'tl_prompts') and hasattr(self, 'sess') and hasattr(self.tl_prompts, 'prompts'):
            prompt_path = checkpoint_path + "_prompts.npy"
            if os.path.exists(prompt_path):
                prompts_value = np.load(prompt_path)
                assign_op = self.tl_prompts.prompts.assign(prompts_value)
                self.sess.run(assign_op)
                print(f"加载红绿灯 prompts 从 {prompt_path}")
                
                # 更新远程环境中的 prompts
                if hasattr(self, 'workers') and hasattr(self.workers, 'remote_workers'):
                    for worker in self.workers.remote_workers():
                        worker.foreach_env.remote(
                            lambda env: env.set_prompts(self.tl_prompts)
                            if hasattr(env, 'set_prompts') else None)
    
        return success

    # # ---------------- 序列化/反序列化安全覆写 -----------------
    # def __getstate__(self):
    #     """获取状态时，如果 workers 尚未建立则跳过保存 worker/optimizer。

    #     目的：避免未完成初始化的实例被不完整 pickle，导致还原崩溃。"""
    #     state = {}
    #     if hasattr(self, "workers"):
    #         try:
    #             state["worker"] = self.workers.local_worker().save()
    #         except Exception as e:
    #             print(f"⚠️ 保存 worker 状态失败（忽略）: {e}")
    #     if hasattr(self, "optimizer") and hasattr(self.optimizer, "save"):
    #         try:
    #             state["optimizer"] = self.optimizer.save()
    #         except Exception as e:
    #             print(f"⚠️ 保存 optimizer 状态失败（忽略）: {e}")
    #     # prompts 的保存已经通过 save_checkpoint 单独处理
    #     return state

    # def __setstate__(self, state):
    #     """延迟恢复 worker/optimizer 状态。

    #     当 Ray 在远程反序列化对象而 self.workers 还未创建时，直接调用
    #     基类逻辑会触发 AttributeError。这里做延迟：把状态缓存，等 _init
    #     完成后（workers 创建好）再在 _maybe_restore_delayed 中恢复。"""
    #     self._delayed_restore_state = state
    #     # 尝试立即恢复（如果此时已经有 workers）
    #     self._maybe_restore_delayed()

    # def _maybe_restore_delayed(self):
    #     if not hasattr(self, "_delayed_restore_state") or self._delayed_restore_state is None:
    #         return
    #     if not hasattr(self, "workers"):
    #         return  # 还没有 workers，继续等待
    #     state = self._delayed_restore_state
    #     try:
    #         if "worker" in state:
    #             self.workers.local_worker().restore(state["worker"])
    #             # 远程 worker 同步
    #             try:
    #                 remote_state = ray.put(state["worker"])  # 可能未 import ray
    #                 for r in self.workers.remote_workers():
    #                     r.restore.remote(remote_state)
    #             except Exception:
    #                 pass
    #         if "optimizer" in state and hasattr(self, "optimizer") and hasattr(self.optimizer, "restore"):
    #             try:
    #                 self.optimizer.restore(state["optimizer"])
    #             except Exception as e:
    #                 print(f"⚠️ 恢复 optimizer 失败（忽略）: {e}")
    #         print("✅ 延迟恢复 trainer 状态完成")
    #     except Exception as e:
    #         print(f"⚠️ 延迟恢复 trainer 状态失败: {e}")
    #     finally:
    #         self._delayed_restore_state = None

    # # 在 _train 开头确保尝试一次延迟恢复
    # def _train(self):  # 重新定义以插入恢复逻辑（保留其余逻辑）
    #     # 1. 若有延迟恢复的序列化状态，先尝试恢复
    #     if hasattr(self, '_maybe_restore_delayed'):
    #         self._maybe_restore_delayed()

    #     # 2. 若 prompts 尚未创建（可能因为 _init 提前 return），尝试补建
    #     if not hasattr(self, 'tl_prompts'):
    #         self._ensure_prompts_created()

    #     # 3. 同步 prompts 到所有环境
    #     if hasattr(self, 'tl_prompts') and hasattr(self, 'workers') and hasattr(self.workers, 'local_worker'):
    #         try:
    #             self.workers.local_worker().foreach_env(
    #                 lambda env: env.set_prompts(self.tl_prompts)
    #                 if hasattr(env, 'set_prompts') else None
    #             )
    #         except Exception as e:
    #             print(f"⚠️ 本地环境同步 prompts 失败: {e}")
    #     if hasattr(self, 'tl_prompts') and hasattr(self, 'workers') and hasattr(self.workers, 'remote_workers'):
    #         try:
    #             for w in self.workers.remote_workers():
    #                 w.foreach_env.remote(
    #                     lambda env: env.set_prompts(self.tl_prompts)
    #                     if hasattr(env, 'set_prompts') else None
    #                 )
    #         except Exception as e:
    #             print(f"⚠️ 远程环境同步 prompts 失败: {e}")

    #     # 4. 调用父类训练
    #     return super()._train()

    # def _ensure_prompts_created(self):
    #     """在 _init 失败提前返回或反序列化后缺少 tl_prompts 时补建。"""
    #     if not hasattr(self, 'workers') or not hasattr(self.workers, 'local_worker'):
    #         return False
    #     # 尝试获取一个 env 实例
    #     envs = []
    #     try:
    #         envs = self.workers.local_worker().foreach_env(lambda e: e)
    #     except Exception as e:
    #         print(f"⚠️ 获取环境实例失败，无法创建 prompts: {e}")
    #         return False
    #     if not envs:
    #         return False
    #     env = envs[0]
    #     # 若还没有会话，尝试取策略会话
    #     if not hasattr(self, 'sess') or self.sess is None:
    #         try:
    #             self.sess = self.get_policy('tl_0')._sess
    #         except Exception as e:
    #             print(f"⚠️ 获取策略会话失败（补建 prompts 跳过）: {e}")
    #             return False
    #     try:
    #         num_traffic_lights = len(env.k.traffic_light.get_ids())
    #     except Exception as e:
    #         print(f"⚠️ 读取红绿灯数量失败: {e}")
    #         return False
    #     try:
    #         with self.sess.graph.as_default():
    #             with tf.variable_scope("tl_prompts_scope", reuse=tf.AUTO_REUSE):
    #                 self.tl_prompts = TrafficLightPrompts(
    #                     num_traffic_lights,
    #                     prompt_dim=8,
    #                     sess=self.sess
    #                 )
    #         # 初始化未初始化变量
    #         uninit = []
    #         for var in tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope="tl_prompts_scope"):
    #             try:
    #                 self.sess.run(var.initializer)
    #             except Exception:
    #                 uninit.append(var)
    #         if uninit:
    #             self.sess.run(tf.variables_initializer(uninit))
    #         env.set_prompts(self.tl_prompts)
    #         print("✅ 动态补建 prompts 成功")
    #         return True
    #     except Exception as e:
    #         print(f"⚠️ 动态补建 prompts 失败: {e}")
    #         return False