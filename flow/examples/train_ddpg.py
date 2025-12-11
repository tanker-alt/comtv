"""Runner script for single and multiagent reinforcement learning experiments.

This script performs an RL experiment using the PPO algorithm. Choice of
hyperparameters can be seen and adjusted from the code below.

Usage
    python train_ppo.py EXP_CONFIG
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

from gym.envs.registration import registry
import os
import argparse
import json
import sys
import debugpy
from copy import deepcopy
import gym
from flow.utils.rllib import FlowParamsEncoder
from flow.utils.registry import make_create_env
from flow.envs.multiagent.my_ddpg_policy import MyDDPGTFPolicy
from flow.envs.multiagent.my_ddpg_trainer import MyDDPGTrainer
from ray.rllib.agents.ddpg.ddpg import DDPGTrainer as BaseDDPGTrainer  # 用于仅加载权重，避免自定义Trainer的额外状态被序列化
from ray.tune.registry import register_trainable



def parse_args(args):
    """Parse training options user can specify in command line.

    Returns
    -------
    argparse.Namespace
        the output parser object
    """
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Parse argument used when running a Flow simulation.",
        epilog="python train_ppo.py EXP_CONFIG")

    # required input parameters
    parser.add_argument(
        'exp_config', type=str,
        help='Name of the experiment configuration file, as located in '
             'exp_configs/rl/singleagent or exp_configs/rl/multiagent.')

    # optional input parameters
    parser.add_argument(
        '--rl_trainer', type=str, default="rllib",
        help='the RL trainer to use. either rllib or Stable-Baselines')

    parser.add_argument(
        '--num_cpus', type=int, default=2,#2
        help='How many CPUs to use')
    parser.add_argument(
        '--num_steps', type=int, default=999,#999
        help='How many total steps to perform learning over')
    parser.add_argument(
        '--rollout_size', type=int, default=1000,#1000
        help='How many steps are in a training batch.')
    # parser.add_argument(
    #     '--checkpoint_path', type=str, default="/home/tk/ray_results/metadata/interTV_1x1grid/MY_DDPG_interTV-v1_68203934_2025-09-15_15-48-4597hp41p3/checkpoint_12/checkpoint-12",#"/home/tk/ray_results/metadata/interTV_1x1grid/MY_DDPG_interTV-v1_49bc7264_2025-07-24_14-13-168uwc7nr1/checkpoint_3/checkpoint-3"
    #     help='Directory with checkpoint to restore training from.')
    parser.add_argument(
        '--checkpoint_path', type=str, default=None,#None
        help='Directory with checkpoint to restore training from.')
    # parser.add_argument(
    #     '--tl_checkpoint_path', type=str, default="/home/tk/ray_results/metadata/interTV_1x1grid/DDPG_interTV-v1_2787b15e_2025-12-03_14-56-128x7xsn0r/checkpoint_90/checkpoint-90",
    #     help='Path to the checkpoint for loading traffic light parameters. If None, traffic light parameters are not loaded.')
    parser.add_argument(
        '--tl_checkpoint_path', type=str, default=None,
        help='Path to the checkpoint for loading traffic light parameters. If None, traffic light parameters are not loaded.')
    return parser.parse_known_args(args)[0]


def setup_exps_rllib(flow_params,
                     n_cpus,
                     n_rollouts,
                     policy_graphs=None,
                     policy_mapping_fn=None,
                     policies_to_train=None):
    """Return the relevant components of an RLlib experiment.

    Parameters
    ----------
    flow_params : dict
        flow-specific parameters (see flow/utils/registry.py)
    n_cpus : int
        number of CPUs to run the experiment over
    n_rollouts : int
        number of rollouts per training iteration
    policy_graphs : dict, optional
    policy_mapping_fn : function, optional
    policies_to_train : list of str, optional
        set in module in exp_configs/rl/multiagent
    Returns
    -------
    str
        name of the training algorithm
    str
        name of the gym environment to be trained
    dict
        training configuration parameters
    """
    from ray import tune
    from ray.tune.registry import register_env

    
    horizon = flow_params['env'].horizon

    # register_trainable("DDPG", MyDDPGTrainer)
    # alg_run = "DDPG"
    register_trainable("MY_DDPG", MyDDPGTrainer)
    # 使用自定义训练器而不是默认DDPG
    alg_run = "MY_DDPG"  # 将 "DDPG" 改为 "MY_DDPG"
        # 获取默认配置的正确方式
    try:
        from ray.rllib.agents.agent import get_agent_class
        agent_cls = get_agent_class(alg_run)
    except:
        # 如果上面的方式失败，直接使用类
        agent_cls = MyDDPGTrainer
    # agent_cls = get_agent_class(alg_run)
    config = deepcopy(agent_cls._default_config)

    # config["num_workers"] = n_cpus
    config["num_workers"] = 0#okey
    config["train_batch_size"] = horizon * n_rollouts
    config["gamma"] = 0.999  # discount rate
    config["model"].update({"fcnet_hiddens": [32, 32, 32]})
    config["horizon"] = horizon
    config["num_gpus"] = 1#1
    config["timesteps_per_iteration"] = horizon * n_rollouts
    config['no_done_at_end'] = True
    config['log_level'] = "ERROR"
    # save the flow params for replay, params.json file DEBUG/ERROR
    flow_json = json.dumps(
        flow_params, cls=FlowParamsEncoder, sort_keys=True, indent=4)
    config['env_config']['flow_params'] = flow_json
    config['env_config']['run'] = alg_run
    config["tau"] = 0.005  # 软更新目标网络的系数
    config["learning_starts"] = 1000  # 开始训练前的采样步数
    config["buffer_size"] = 50000  # Replay Buffer 的容量1000000
    # multiagent configuration
    if policy_graphs is not None:
        print("policy_graphs", policy_graphs)
        config['multiagent'].update({'policies': policy_graphs})
    if policy_mapping_fn is not None:
        config['multiagent'].update(
            {'policy_mapping_fn': tune.function(policy_mapping_fn)})
    if policies_to_train is not None:
        config['multiagent'].update({'policies_to_train': policies_to_train})
    print(f"训练策略: {policies_to_train}")
    print(f"固定策略: {[p for p in policy_graphs.keys() if p not in policies_to_train]}")


    # 动态生成环境名称
    env_name = "interTV-v1"  # 或者从 flow_params 中动态获取
    # 检查并删除已注册的环境
    if env_name in gym.envs.registration.registry.env_specs:
        print(f"Removing previously registered environment: {env_name}")
        del gym.envs.registration.registry.env_specs[env_name]

    create_env, gym_name = make_create_env(params=flow_params)

    # Register as rllib env
    if gym_name in registry.env_specs:
        print("Remove {} from registry".format(gym_name))#此行不加也可以
        del gym.envs.registration.registry.env_specs[gym_name]
    register_env(gym_name, create_env)
    return alg_run, gym_name, config


def train_rllib(submodule, flags):
    """Train policies using the PPO algorithm in RLlib."""
    import ray
    from ray.tune import run_experiments
    debugpy.listen(("localhost", 6789))
    debugpy.wait_for_client()
    flow_params = submodule.flow_params
    n_cpus = submodule.N_CPUS
    n_rollouts = submodule.N_ROLLOUTS
    policy_graphs = getattr(submodule, "POLICY_GRAPHS", None)
    policy_mapping_fn = getattr(submodule, "policy_mapping_fn", None)
    policies_to_train = getattr(submodule, "policies_to_train", None)

    alg_run, gym_name, config = setup_exps_rllib(
        flow_params, n_cpus, n_rollouts,
        policy_graphs, policy_mapping_fn, policies_to_train)
    ray.init(num_cpus=n_cpus + 1,local_mode=True)  # , object_store_memory=200 * 1024 * 1024
    # ray.init(num_cpus=n_cpus + 1)
    exp_config = {
        "run": alg_run,
        "env": gym_name,
        "config": {
            **config
        },
        "checkpoint_freq": 3,
        "local_dir": "/home/tk/ray_results/metadata/",
        "checkpoint_at_end": True,
        "max_failures": 999,
        "stop": {
            "training_iteration": flags.num_steps,
        },
    }

    if flags.checkpoint_path is not None:
        exp_config['restore'] = flags.checkpoint_path
    run_experiments({flow_params["exp_tag"]: exp_config})

def train_rllib_fixrl(submodule, flags):
    """Train policies using the PPO algorithm in RLlib."""
    import ray
    from ray.tune import run_experiments

    debugpy.listen(("localhost", 6789))
    debugpy.wait_for_client()
    debugpy.breakpoint()
    flow_params = submodule.flow_params
    n_cpus = submodule.N_CPUS
    n_rollouts = submodule.N_ROLLOUTS
    policy_graphs = getattr(submodule, "POLICY_GRAPHS", None)
    policy_mapping_fn = getattr(submodule, "policy_mapping_fn", None)
    policies_to_train = getattr(submodule, "policies_to_train", None)
    # # 检查是否提供了 checkpoint 路径
    # if flags.checkpoint_path is not None:
    #     print(f"从 checkpoint '{flags.checkpoint_path}' 加载模型")
    # 设置实验配置
    alg_run, gym_name, config = setup_exps_rllib(
        flow_params, n_cpus, n_rollouts,
        policy_graphs, policy_mapping_fn, policies_to_train
    )

    # 初始化 Ray
    ray.init(num_cpus=n_cpus + 1, local_mode=True)#断点调试
    # ray.init(num_cpus=n_cpus + 1, local_mode=False)

    # 加载 tl_0 策略的权重
    if flags.tl_checkpoint_path is not None:
        print(f"加载红绿灯 checkpoint(仅提取策略权重): {flags.tl_checkpoint_path}")
        # 仅使用基础DDPGTrainer来提取策略权重，避免自定义Trainer在反序列化阶段触发 workers 缺失错误
        try:
            weight_loader = BaseDDPGTrainer(env=gym_name, config=config)
            weight_loader.restore(flags.tl_checkpoint_path)
            tl_0_weights = weight_loader.get_policy("tl_0").get_weights()
            # 放入 env_config 供真正的 MyDDPGTrainer 在 _init 中注入
            config["env_config"]["initial_tl_weights"] = tl_0_weights
            print("✅ 已从 checkpoint 中提取 tl_0 策略权重，并写入 initial_tl_weights")
        except Exception as e:
            print(f"⚠️ 提取 tl_0 策略权重失败: {e}")
        finally:
            # 显式删除，防止被闭包引用导致序列化整个对象
            try:
                del weight_loader
            except NameError:
                pass





    # 配置实验
    exp_config = {
        "run": alg_run,
        "env": gym_name,
        "config": {
            **config
        },
        "checkpoint_freq": 1,
        "local_dir": "/home/tk/ray_results/metadata/",
        "checkpoint_at_end": True,
        "max_failures": 999,
        "stop": {
            "training_iteration": flags.num_steps,
        },
    }


    # if flags.tl_checkpoint_path is not None:
    #     flow_params["env"].additional_params["use_prompt"] = True
    # flow_json = json.dumps(
    #         flow_params, cls=FlowParamsEncoder, sort_keys=True, indent=4)
    # config['env_config']['flow_params'] = flow_json
    # module_ma = __import__(
    #     "exp_configs.rl.multiagent", fromlist=[flags.exp_config])
    
    # flow_params = submodule2.flow_params
    # n_cpus = submodule2.N_CPUS
    # n_rollouts = submodule2.N_ROLLOUTS
    # policy_graphs = getattr(submodule2, "POLICY_GRAPHS", None)
    # policy_mapping_fn = getattr(submodule2, "policy_mapping_fn", None)
    # policies_to_train = getattr(submodule2, "policies_to_train", None)
    # alg_run, gym_name, config = setup_exps_rllib(
    #     flow_params, n_cpus, n_rollouts,
    #     policy_graphs, policy_mapping_fn, policies_to_train
    # )

        # 如果提供了 checkpoint 路径，则恢复训练
    if flags.checkpoint_path is not None:
        exp_config['restore'] = flags.checkpoint_path

    run_experiments({flow_params["exp_tag"]: exp_config})
    

def train_coder():
    return
def main(args):
    """Perform the training operations."""
    # Parse script-level arguments (not including package arguments).
    # debugpy.listen(("localhost", 6789))
    # debugpy.wait_for_client()
    # debugpy.breakpoint()
    flags = parse_args(args)
    # Import relevant information from the exp_config script.
    module = __import__(
        "exp_configs.rl.singleagent", fromlist=[flags.exp_config])
    module_ma = __import__(
        "exp_configs.rl.multiagent", fromlist=[flags.exp_config])

    # Import the submodule containing the specified exp_config and determine
    # whether the environment is single agent or multiagent.
    if hasattr(module, flags.exp_config):
        submodule = getattr(module, flags.exp_config)
    elif hasattr(module_ma, flags.exp_config):
        submodule = getattr(module_ma, flags.exp_config)
        assert flags.rl_trainer.lower() in ["rllib", "h-baselines"], \
            "Currently, multiagent experiments are only supported through "\
            "RLlib. Try running this experiment using RLlib: " \
            "'python train_ppo.py EXP_CONFIG'"
    else:
        raise ValueError("Unable to find experiment config.")
    train_rllib_fixrl(submodule, flags)
    # train_rllib(submodule, flags)


if __name__ == "__main__":
    main(sys.argv[1:])
