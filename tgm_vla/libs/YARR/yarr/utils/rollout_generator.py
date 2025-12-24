from multiprocessing import Value

import numpy as np
import torch
from collections import deque
from contextlib import contextmanager

from yarr.agents.agent import Agent
from yarr.envs.env import Env
from yarr.utils.transition import ReplayTransition
from yarr.agents.agent import ActResult


class RolloutGenerator(object):

    def __init__(self, env_device = 'cuda:0'):
        self._env_device = env_device
        self.obs_buffer = None

    def _get_type(self, x):
        if x.dtype == np.float64:
            return np.float32
        return x.dtype


    def _init_obs_history(self, obs, timesteps):
        return {
            k: deque([np.asarray(v, dtype=self._get_type(v))] * timesteps, 
            maxlen=timesteps)
            for k, v in obs.items()
        }


    def generator(
        self,
        step_signal: Value,  # Shared multiprocessing step signal for coordinating training
        env: Env,             # Environment object for agent interactions
        agent: Agent,         # Agent object responsible for action decisions
        episode_length: int,  # Maximum steps per episode
        timesteps: int,       # Observation history window size (for temporal models)
        eval: bool,           # Flag for evaluation mode
        eval_demo_seed: int = 0,        # Demo seed for evaluation scenarios
        record_enabled: bool = False,   # Enable environment recording
        replay_ground_truth: bool = False  # Replay pre-defined ground truth actions
    ):
        """Trajectory generator producing environment-agent interaction transitions.
        
        Yields:
            ReplayTransition: State transitions with observation, action, reward, and metadata.
        
        Features:
            - Supports training/evaluation modes
            - Ground truth action replay
            - Terminal state handling
            - Observation history buffering
            - Environment recording control
        """          
        
        # Environment Initialization ==============================================
        if eval:
            # Evaluation mode: Reset to specific demonstration scenario
            obs = env.reset_to_demo(eval_demo_seed)
            # Load pre-recorded actions for imitation learning scenarios
            if replay_ground_truth:
                gt_actions = env.get_ground_truth_action(eval_demo_seed)
        else:
            # Training mode: Standard environment reset
            obs = env.reset()
        
        # Agent state reset
        agent.reset()
        
        # Initialize observation history buffer:
        # Maintains sliding window of observations for temporal models
        obs_history = {
            k: [np.array(v, dtype=self._get_type(v))] * timesteps 
            for k, v in obs.items()
        }

        # Main Episode Loop ======================================================
        for step in range(episode_length):
            # Prepare model inputs ------------------------------------------------
            # Convert history to PyTorch tensors and move to target device (e.g., GPU)
            prepped_data = {
                k: torch.tensor(np.array([v]), device=self._env_device) 
                for k, v in obs_history.items()
            }

            # Action Generation Phase --------------------------------------------
            if not replay_ground_truth:
                # Standard mode: Agent generates actions
                # Deterministic policy during evaluation
                act_result = agent.act(
                    # step_signal.value, 
                    observation=prepped_data, 
                    # deterministic=eval
                )
            else:
                # Ground truth replay: Use pre-recorded actions
                if step >= len(gt_actions):  # Early termination if out of actions
                    return
                act_result = ActResult(gt_actions[step])  # Wrap action in result object

            # Data Format Conversion ---------------------------------------------
            # Convert agent outputs to numpy arrays
            agent_obs_elems = {
                k: np.array(v) 
                for k, v in act_result.observation_elements.items()
            }
            extra_replay_elements = {
                k: np.array(v) 
                for k, v in act_result.replay_elements.items()
            }
            # print('task_id: ',env.active_task_id)
            # print(act_result.action.shape)
            # print(act_result.action)
            # print('')
            # if env.active_task_id == 0:
            #     act_result.action[-1] = 1
            # elif env.active_task_id == 1:
            #     act_result.action[-1] = 0
            # else:
            #     act_result.action[-1] = 0
            # act_result.action[-1] = 1
            # Environment Step Execution -----------------------------------------

            # if eval_demo_seed == 5:
            #     if step == 2:
            #         act_result.action[:3] = [0.19720984,  0.30220985,  1.03582597]
            # if step > 2 and act_result.action[1] < 0:
            #     act_result.action[2] += 0.008
            # if step == 1:
            #     act_result.action[7] = 0
            # print("step: ",step, ' act_result: ',act_result.action[7:-1])
            # print("step: ",step, ' act_result: ',act_result.action[:3])

            transition = env.step(act_result)  # Execute action and get transition
            obs_tp1 = dict(transition.observation)  # Next timestep observation (t+1)
            
            # if transition.terminal == True:
            #     if transition.reward == 0:
            #         print("step: ",step, ' act_result: ',act_result.action)
            # print("step: ",step, ' act_result: ',act_result.action)
            # print('reward:',transition.reward) 
            # print('terminal:',transition.terminal)
            # print('')

            # Terminal State Handling ---------------------------------------------
            timeout = False
            if step == episode_length - 1:  # Episode length cap reached
                # Mark timeout if not naturally terminal
                timeout = not transition.terminal
                if timeout:
                    transition.terminal = True  # Force terminal state
                    # Set environment reset flag
                    if "needs_reset" in transition.info:
                        transition.info["needs_reset"] = True

            # Observation Aggregation --------------------------------------------
            # Merge current obs, agent-generated elements, and replay extras
            obs_and_replay_elems = {}
            obs_and_replay_elems.update(obs)
            obs_and_replay_elems.update(agent_obs_elems)
            obs_and_replay_elems.update(extra_replay_elements)

            # Update Observation History -----------------------------------------
            # Maintain sliding window: append new, remove oldest
            for k in obs_history.keys():
                obs_history[k].append(transition.observation[k])
                obs_history[k].pop(0)

            # Add Environment Metadata -------------------------------------------
            transition.info["active_task_id"] = env.active_task_id  # Current task ID

            # Build Replay Transition Object -------------------------------------
            replay_transition = ReplayTransition(
                obs_and_replay_elems,        # Aggregated observations
                act_result.action,           # Executed action
                transition.reward,           # Reward received
                transition.terminal,         # Natural termination flag
                timeout,                     # Timeout termination flag
                summaries=transition.summaries,  # Training summaries (e.g., logging)
                info=transition.info         # Additional metadata
            )
            
            
            # Final State Processing ---------------------------------------------
            if transition.terminal or timeout:
                # Handle agent-provided terminal observations
                if len(act_result.observation_elements) > 0:
                    # Prepare data for terminal state action call
                    prepped_data = {
                        k: torch.tensor([v], device=self._env_device) 
                        for k, v in obs_history.items()
                    }
                    # Get final observation elements from agent
                    act_result = agent.act(
                        # step_signal.value, 
                        observation=prepped_data, 
                        # deterministic=eval
                    )
                    agent_obs_elems_tp1 = {
                        k: np.array(v) 
                        for k, v in act_result.observation_elements.items()
                    }
                    
                    obs_tp1.update(agent_obs_elems_tp1)  # Update final observation
                
                # Attach final observation to transition
                replay_transition.final_observation = obs_tp1

            # Recording Control --------------------------------------------------
            if record_enabled and (transition.terminal or timeout or step == episode_length - 1):
                # Trigger recording finalization (e.g., save video)
                env.env._action_mode.arm_action_mode.record_end(
                    env.env._scene,
                    steps=60, 
                    step_scene=True
                )

            # Update Current Observation -----------------------------------------
            obs = dict(transition.observation)

            # Yield Transition Data ----------------------------------------------
            yield replay_transition  # Generator-style data emission

            # Early Termination Check --------------------------------------------
            if transition.info.get("needs_reset", transition.terminal):
                return  # End episode if environment requires reset
