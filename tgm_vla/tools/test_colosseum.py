import os
from pathlib import Path
import yaml
import torch
import cv2
import csv
import sys
import numpy as np
from copy import deepcopy
import traceback
import gc
from typing import List, Dict, Optional
from multiprocessing import Value

# Suppress unnecessary logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["BITSANDBYTES_NOWELCOME"] = "1"

# RLBench and YARR components
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.action_modes.action_mode import MoveArmThenGripper
from yarr.utils.rollout_generator import RolloutGenerator
from yarr.utils.stat_accumulator import SimpleAccumulator
from yarr.agents.agent import VideoSummary

# Custom components
from tgm_vla.utils.custom_rlbench_env import CustomMultiTaskRLBenchEnv2
from tgm_vla.utils.peract_utils import SCENE_BOUNDS, IMAGE_SIZE, CAMERAS
from tgm_vla.utils.rlbench_planning import EndEffectorPoseViaPlanning2
from tgm_vla.utils.rvt_utils import load_agent_only_model as load_agent_state
from tgm_vla.utils.rvt_utils import get_eval_parser, COLOSSEUM_TASKS
from tgm_vla.utils.model_utils import logger, get_model_index, get_model_size, get_colosseum_task_classes
from tgm_vla.libs.peract.helpers.utils import create_obs_config

import tgm_vla.configs.default.exp_cfg as default_exp_cfg
import tgm_vla.configs.default.mvt_cfg as default_mvt_cfg

from tgm_vla.agent.tgmvla_agent import TGMVLA_Agent
from tgm_vla.network.mvt import MVT_Network




def load_agent(args) -> torch.nn.Module:
    """Improved model loading with better config handling."""
    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    
    try:
        return _load_custom_agent(args, device)
    except Exception as e:
        logger.error(f"Failed to load agent: {str(e)}")
        traceback.print_exc()
        sys.exit(1)


def _load_custom_agent(args, device) -> torch.nn.Module:
    """Load custom agent with enhanced validation."""
    model_path = args.model_path
    model_folder = os.path.join(os.path.dirname(model_path))

    # load exp_cfg
    exp_cfg = default_exp_cfg.get_cfg_defaults()
    if args.exp_cfg_path != None:
        exp_cfg.merge_from_file(args.exp_cfg_path)
    else:
        exp_cfg.merge_from_file(os.path.join("configs", "exp_colosseum_cfg.yaml"))

    # NOTE: to not use place_with_mean in evaluation
    # needed for rvt-1 but not rvt-2
    if not args.use_input_place_with_mean:
        # for backward compatibility
        old_place_with_mean = exp_cfg.rvt.place_with_mean
        exp_cfg.rvt.place_with_mean = True
    exp_cfg.freeze()
    
    # load mvt_cfg
    mvt_cfg = default_mvt_cfg.get_cfg_defaults()
    if args.mvt_cfg_path != None:
        mvt_cfg.merge_from_file(args.mvt_cfg_path)
    else:
        mvt_cfg.merge_from_file(os.path.join("configs", "mvt_cfg.yaml"))

    mvt_cfg.freeze()

    # for rvt-2 we do not change place_with_mean regardless of the arg
    # done this way to ensure backward compatibility and allow the
    # flexibility for rvt-1
    if mvt_cfg.stage_two:
        exp_cfg.defrost()
        exp_cfg.rvt.place_with_mean = old_place_with_mean
        exp_cfg.freeze()


    # Model initialization
    tgmvla_network = MVT_Network(
        renderer_device=device,
        rank=0,
        **mvt_cfg
    )
    
    # Log model details
    # get_model_size(tgmvla_network)

    agent = TGMVLA_Agent(
        network=tgmvla_network.to(device),
        image_resolution=[IMAGE_SIZE, IMAGE_SIZE],
        add_lang=mvt_cfg.add_lang,
        stage_two=mvt_cfg.stage_two,
        rot_ver=mvt_cfg.rot_ver,
        scene_bounds=SCENE_BOUNDS,
        cameras=CAMERAS,
        log_dir=Path(args.eval_log_dir) / "eval_run",
        **exp_cfg.peract,
        **exp_cfg.rvt,
    )

    # Load weights
    try:
        agent.build(training=False, device=device)
        load_agent_state(model_path, agent)
    except Exception as e:
        raise RuntimeError(f"Failed to load weights: {str(e)}")

    agent.eval()
    agent.load_clip()

    return agent


def load_rlbench_env(args) -> CustomMultiTaskRLBenchEnv2:
    """Initialize RLBench environment with validation."""
    obs_config = create_obs_config(
        CAMERAS, 
        [IMAGE_SIZE, IMAGE_SIZE],
        method_name="",
        use_mask_from_replay=False
    )

    action_mode = MoveArmThenGripper(
        arm_action_mode = EndEffectorPoseViaPlanning2(),
        gripper_action_mode = Discrete()
    )
    task_classes, task_class_base, task_class_variation_idx = get_colosseum_task_classes(args.tasks)

    rl_env =  CustomMultiTaskRLBenchEnv2(
        task_classes=task_classes,
        observation_config=obs_config,
        action_mode=action_mode,
        dataset_root=args.eval_datafolder,
        episode_length=args.episode_length,
        headless=args.headless,
        swap_task_every=args.eval_episodes,
        include_lang_goal_in_obs=True,
        time_in_state=True,
        record_every_n=1 if args.save_video else -1,
        base_cfg_name=task_class_base,
        task_class_variation_idx=task_class_variation_idx,
    )
    rl_env.eval = True

    return rl_env


@torch.no_grad()
def evaluate_task(
    agent: torch.nn.Module,
    eval_env: CustomMultiTaskRLBenchEnv2,
    args
) -> Dict[str, float]:
    """Evaluate single task with enhanced error handling."""
    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"

    # evaluate agent
    rollout_generator = RolloutGenerator(device)
    stats_accumulator = SimpleAccumulator(eval_video_fps=30)
    
    eval_env.launch()

    current_task_id = -1
    tasks = COLOSSEUM_TASKS if args.tasks[0] == "all" else args.tasks
    num_tasks = len(tasks)
    step_signal = Value("i", -1)

    scores = []
    for task_id in range(num_tasks):
        task_rewards = []
        for ep in range(args.start_episode, args.start_episode + args.eval_episodes):

            episode_rollout = []
            generator = rollout_generator.generator(
                step_signal=step_signal,
                env=eval_env,
                agent=agent,
                episode_length=args.episode_length,
                timesteps=1,
                eval=True,
                eval_demo_seed=ep,
                record_enabled=False,
                replay_ground_truth=args.ground_truth,
            )
            try:
                for replay_transition in generator:
                    episode_rollout.append(replay_transition)
            except StopIteration as e:
                continue
            except Exception as e:
                eval_env.shutdown()
                raise e

            for transition in episode_rollout:
                stats_accumulator.step(transition, True)
                current_task_id = transition.info["active_task_id"]
                assert current_task_id == task_id

            task_name = tasks[task_id]
            reward = episode_rollout[-1].reward
            task_rewards.append(reward)
            lang_goal = eval_env._lang_goal

            logger.info(
                f"Evaluating {task_name} | Episode {ep} | Score: {reward} | Episode Length: {len(episode_rollout)} | Lang Goal: {lang_goal}"
            )
            
        # report summaries
        summaries = []
        summaries.extend(stats_accumulator.pop())
        task_name = tasks[task_id]
        
        task_score = save_results(task_name, summaries, task_rewards, args)
        scores.append(task_score)
            
            
    # also add average scores at the end
    with open(os.path.join(args.log_dir, args.csv_file), "a") as csv_fp:
        fieldnames = ["task", "success rate", "length", "total_transitions"]
        csv_writer = csv.DictWriter(csv_fp, fieldnames=fieldnames)
        csv_results = {"task": "average"}
        csv_results["success rate"] = sum(scores) / len(scores)
        csv_writer.writerow(csv_results)

    eval_env.shutdown()
    csv_fp.close()

    # unloading clip to save memory
    # if isinstance(agent, sam2e_agent.SAM2E_Agent):
    agent.unload_clip()
    agent._network.free_mem()

    return scores
    
    
def save_results(task_name, summaries, task_rewards, args):
    """Save results with atomic write for crash safety."""
    log_dir = args.log_dir
    csv_file = args.csv_file
    if not os.path.exists(os.path.join(log_dir, csv_file)):
        with open(os.path.join(log_dir, csv_file), "w") as csv_fp:
            fieldnames = ["task", "success rate", "length", "total_transitions"]
            csv_writer = csv.DictWriter(csv_fp, fieldnames=fieldnames)
            csv_writer.writeheader()
    # writer csv first
    with open(os.path.join(log_dir, csv_file), "a") as csv_fp:
        fieldnames = ["task", "success rate", "length", "total_transitions"]
        csv_writer = csv.DictWriter(csv_fp, fieldnames=fieldnames)
        csv_results = {"task": task_name}
        for s in summaries:
            if s.name == "eval_envs/return":
                csv_results["success rate"] = s.value
            elif s.name == "eval_envs/length":
                csv_results["length"] = s.value
            elif s.name == "eval_envs/total_transitions":
                csv_results["total_transitions"] = s.value
            if "eval" in s.name:
                s.name = "%s/%s" % (s.name, task_name)
        csv_writer.writerow(csv_results)

    if len(summaries) > 0:
        task_score = [
            s.value for s in summaries if f"eval_envs/return/{task_name}" in s.name
        ][0]
    else:
        task_score = "unknown"

    logger.info(f"Finished {task_name} | Final Score: {task_score}\n")


    if args.save_video:
        record_fps = 25
        record_folder = os.path.join(log_dir, "videos")
        os.makedirs(record_folder, exist_ok=True)
        video_success_cnt = 0
        video_fail_cnt = 0
        video_cnt = 0
        for summary in summaries:
            if isinstance(summary, VideoSummary):
                video = deepcopy(summary.value)
                video = np.transpose(video, (0, 2, 3, 1))
                video = video[:, :, :, ::-1]

                test_frame = video[0]
                # cv2.imwrite('test_frame.jpg', test_frame)
                logger.debug("Data range: (%d, %d)", test_frame.min(), test_frame.max())  # 0-255
                logger.debug("Frame shape: {test_frame.shape}")  # (H, W, 3)
                logger.debug("Data type: {test_frame.dtype}")       # uint8

                # Create video writer
                height, width = test_frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
                
                if task_rewards[video_cnt] > 99:
                    video_path = os.path.join(
                        record_folder,
                        f"{task_name}_success_{video_success_cnt}.mp4"
                    )
                    video_success_cnt += 1
                else:
                    video_path = os.path.join(
                        record_folder, 
                        f"{task_name}_fail_{video_fail_cnt}.mp4"
                    )
                    video_fail_cnt += 1
                video_cnt += 1

                writer = cv2.VideoWriter(video_path, fourcc, record_fps, (width, height))
                for idx in range(len(video) - 10):
                    writer.write(video[idx])
                writer.release()
                logger.info(f"Video saved: {video_path}\n")

    return task_score


def main(args):
    """Main evaluation pipeline with resource management."""

    # Initialize components
    model_path = os.path.join(args.model_folder, args.model_name)
    args.model_path = model_path
    agent_eval_log_dir = os.path.join(
            args.eval_log_dir, os.path.basename(model_path).split(".")[0]
    )
    os.makedirs(agent_eval_log_dir, exist_ok=True)
    args.log_dir = agent_eval_log_dir
    args.csv_file = "eval_results.csv"

    agent = load_agent(args)
    env = load_rlbench_env(args)

    try:
        # Run evaluation
        scores = evaluate_task(agent, env, args)

        # Final report
        logger.info("Tasks: %s", scores)
        avg_success = sum(scores) / len(scores)
        logger.info(f"Average success rate: {avg_success:.2f}")

    finally:
        # Cleanup resources
        del agent
        torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    parser = get_eval_parser()
    args = parser.parse_args()

    # Create log directory
    if args.log_name is None:
        args.log_name = "none"
    if not (args.peract_official):
        args.eval_log_dir = os.path.join(args.model_folder, args.log_name)
    else:
        args.eval_log_dir = os.path.join(args.peract_model_dir, args.log_name)

    os.makedirs(args.eval_log_dir, exist_ok=True)
    
    # save the arguments for future reference
    with open(os.path.join(args.eval_log_dir, "eval_config.yaml"), "w") as fp:
        yaml.dump(args.__dict__, fp)

    main(args)