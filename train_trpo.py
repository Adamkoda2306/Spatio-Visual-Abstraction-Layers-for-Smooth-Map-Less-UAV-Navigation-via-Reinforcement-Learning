"""
Train a TRPO policy (sb3-contrib) over the compact 28-dim spatio-visual
state space produced by airsim_env.AirSimUAVEnv (Section 3.4, Eq. 15: KL
trust-region constraint).

Usage:
    # random goal each episode (generalizing policy)
    env\\Scripts\\python.exe train_trpo.py --timesteps 1000000 --alpha 0.01

    # train to reach one fixed (x, y, z) NED destination => goal 131.94, -275.53, 0.5
    env\\Scripts\\python.exe train_trpo.py --timesteps 1000000 --alpha 0.01 --goal_x 131.94 --goal_y -275.53 --goal_z 0.5
"""

import argparse
import os

from sb3_contrib import TRPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList

import config
from airsim_env import AirSimUAVEnv
from callbacks import EpisodeLogCallback


def make_env(goal=None):
    env = AirSimUAVEnv(goal=goal)
    return Monitor(env)

def linear_schedule(initial_value: float, final_value: float = 0.0):
    """Linearly anneal a hyperparameter (e.g. learning rate) over training,
    as a function of the fraction of training remaining (1.0 -> 0.0)."""
    def schedule(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return schedule


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=config.TOTAL_TIMESTEPS)
    parser.add_argument("--alpha", type=float, default=config.ALPHA_SMOOTH,
                         help="velocity smoothing coefficient (Table 2)")
    parser.add_argument("--resume", type=str, default=None, help="path to a .zip checkpoint to resume from")
    parser.add_argument("--goal_x", type=float, default=None, help="fixed training goal X (NED, meters)")
    parser.add_argument("--goal_y", type=float, default=None, help="fixed training goal Y (NED, meters)")
    parser.add_argument("--goal_z", type=float, default=None, help="fixed training goal Z (NED, meters, negative=up)")
    parser.add_argument("--fixed_goal", action="store_true",
                         help="train toward config.FIXED_GOAL instead of sampling a new random goal every episode")
    args = parser.parse_args()

    config.ALPHA_SMOOTH = args.alpha

    if not args.fixed_goal:
        config.FIXED_GOAL = None  # random goals by default; explicit --goal_* still wins

    goal = None
    if args.goal_x is not None and args.goal_y is not None and args.goal_z is not None:
        goal = (args.goal_x, args.goal_y, args.goal_z)
        print(f"Training toward fixed goal: {goal}")
    elif config.FIXED_GOAL is not None:
        print(f"Training toward config.FIXED_GOAL: {config.FIXED_GOAL}")
    else:
        print("Random goal sampled each episode.")

    os.makedirs(config.LOG_DIR, exist_ok=True)
    os.makedirs(config.MODEL_DIR, exist_ok=True)

    env = make_env(goal=goal)

    if args.resume:
        model = TRPO.load(args.resume, env=env, tensorboard_log=config.LOG_DIR)
    else:
        model = TRPO(
            "MlpPolicy",
            env,
            learning_rate=linear_schedule(3e-4, 1e-5),
            n_steps=2048,
            batch_size=256,
            gamma=0.99,
            gae_lambda=0.95,
            target_kl=0.01,          # Eq. 15, trust-region bound delta
            cg_max_steps=15,
            n_critic_updates=10,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
            tensorboard_log=config.LOG_DIR,
            verbose=1,
        )

    checkpoint_cb = CheckpointCallback(
        save_freq=50_000,
        save_path=config.MODEL_DIR,
        name_prefix=f"trpo_uav_alpha{args.alpha}",
    )
    episode_log_cb = EpisodeLogCallback(
        best_model_path=os.path.join(config.MODEL_DIR, f"trpo_uav_best_alpha{args.alpha}.zip"))
    callback = CallbackList([checkpoint_cb, episode_log_cb])

    model.learn(total_timesteps=args.timesteps, callback=callback, tb_log_name="trpo")

    final_path = os.path.join(config.MODEL_DIR, f"trpo_uav_final_alpha{args.alpha}.zip")
    model.save(final_path)
    print(f"Saved final TRPO model to {final_path}")

    env.close()


if __name__ == "__main__":
    main()
