# Copyright (c) 2022-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].


import numpy as np
import matplotlib.pyplot as plt
from typing import Type, List

from rlbench import ObservationConfig, ActionMode
from rlbench.backend.exceptions import InvalidActionError
from rlbench.backend.observation import Observation
from rlbench.backend.task import Task
from yarr.agents.agent import ActResult, VideoSummary, TextSummary
from yarr.envs.rlbench_env import RLBenchEnv, MultiTaskRLBenchEnv
from yarr.utils.observation_type import ObservationElement
from yarr.utils.transition import Transition
from yarr.utils.process_str import change_case

from pyrep.const import RenderMode
from pyrep.errors import IKError, ConfigurationPathError
from pyrep.objects import VisionSensor, Dummy

from tgm_vla.utils.model_utils import logger
from tgm_vla.utils.multitask_rlbench_env import MultiTaskRLBenchEnv

class CustomMultiTaskRLBenchEnv(MultiTaskRLBenchEnv):

    def __init__(self,
                 task_classes: List[Type[Task]],
                 observation_config: ObservationConfig,
                 action_mode: ActionMode,
                 episode_length: int,
                 dataset_root: str = '',
                 channels_last: bool = False,
                 reward_scale=100.0,
                 headless: bool = True,
                 swap_task_every: int = 1,
                 time_in_state: bool = False,
                 include_lang_goal_in_obs: bool = False,
                 record_every_n: int = 20,
                 base_cfg_name=None,
                 task_class_variation_idx=None):
        
        super(CustomMultiTaskRLBenchEnv, self).__init__(
            task_classes, observation_config, action_mode, dataset_root,
            channels_last, headless=headless, swap_task_every=swap_task_every,
            include_lang_goal_in_obs=include_lang_goal_in_obs, 
            base_cfg_name=base_cfg_name,
            task_class_variation_idx=task_class_variation_idx)
        self._reward_scale = reward_scale
        self._episode_index = 0
        self._record_current_episode = False
        self._record_cam = None
        self._previous_obs, self._previous_obs_dict = None, None
        self._recorded_images = []
        self._episode_length = episode_length
        self._time_in_state = time_in_state
        self._record_every_n = record_every_n
        self._i = 0
        self._error_type_counts = {
            'IKError': 0,
            'ConfigurationPathError': 0,
            'InvalidActionError': 0,
        }
        self._last_exception = None

    @property
    def observation_elements(self) -> List[ObservationElement]:
        obs_elems = super(CustomMultiTaskRLBenchEnv, self).observation_elements
        for oe in obs_elems:
            if oe.name == 'low_dim_state':
                oe.shape = (oe.shape[0] - 7 * 3 + int(self._time_in_state),)  # remove pose and joint velocities as they will not be included
                self.low_dim_state_len = oe.shape[0]
        return obs_elems

    def extract_obs(self, obs: Observation, t=None, prev_action=None):
        obs.joint_velocities = None
        grip_mat = obs.gripper_matrix
        grip_pose = obs.gripper_pose
        joint_pos = obs.joint_positions
        obs.gripper_pose = None
        # obs.gripper_pose = None
        obs.gripper_matrix = None
        obs.wrist_camera_matrix = None
        obs.joint_positions = None
        if obs.gripper_joint_positions is not None:
            obs.gripper_joint_positions = np.clip(
                obs.gripper_joint_positions, 0., 0.04)

        obs_dict = super(CustomMultiTaskRLBenchEnv, self).extract_obs(obs)

        if self._time_in_state:
            time = (1. - ((self._i if t is None else t) / float(
                self._episode_length - 1))) * 2. - 1.
            obs_dict['low_dim_state'] = np.concatenate(
                [obs_dict['low_dim_state'], [time]]).astype(np.float32)

        obs.gripper_matrix = grip_mat
        # obs.gripper_pose = grip_pose
        obs.joint_positions = joint_pos
        obs.gripper_pose = grip_pose
        # obs_dict['gripper_pose'] = grip_pose
        return obs_dict

    def launch(self):
        super(CustomMultiTaskRLBenchEnv, self).launch()
        self._task._scene.register_step_callback(self._my_callback)
        if self.eval:
            # 创建虚拟摄像头占位对象
            cam_placeholder = Dummy('cam_cinematic_placeholder')
            cam_base = Dummy('cam_cinematic_base')
            cam_base.rotate([0, 0, np.pi * 0.75])

            # 创建视觉传感器（摄像头）
            self._record_cam = VisionSensor.create([320, 180])
            self._record_cam.set_explicit_handling(True) # 手动控制帧捕获
            self._record_cam.set_pose(cam_placeholder.get_pose())
            self._record_cam.set_render_mode(RenderMode.OPENGL)

    def reset(self) -> dict:
        self._i = 0
        self._previous_obs_dict = super(CustomMultiTaskRLBenchEnv, self).reset()
        self._record_current_episode = (
                self.eval and self._episode_index % self._record_every_n == 0)
        self._episode_index += 1
        self._recorded_images.clear()
        return self._previous_obs_dict

    def register_callback(self, func):
        self._task._scene.register_step_callback(func)

    def _my_callback(self):
        if self._record_current_episode:
            self._record_cam.handle_explicitly()
            cap = (self._record_cam.capture_rgb() * 255).astype(np.uint8)
            self._recorded_images.append(cap)

    def _append_final_frame(self, success: bool):
        # capture last frame state
        self._record_cam.handle_explicitly()
        img = (self._record_cam.capture_rgb() * 255).astype(np.uint8)
        self._recorded_images.append(img)
        
        # Generate 10 frames with pure color（Green/red for success/failure）
        final_frames = np.zeros((10, ) + img.shape[:2] + (3,), dtype=np.uint8)
        channel = 1 if success else 0  # 1=green，0=red
        final_frames[:, :, :, channel] = 255

        self._recorded_images.extend(list(final_frames))

    def step(self, act_result: ActResult) -> Transition:
        """Execute one environment step given an action.
        
        Args:
            act_result: Contains action to execute and related metadata
            
        Returns:
            Transition: Next observation, reward, terminal flag, and summaries
        """
        action = act_result.action  # Extract action from result object
        success = False  # Initialize success flag
        obs = self._previous_obs_dict  # Fallback observation if action fails

        try:
            # Attempt to execute the action in the task
            obs, reward, terminal = self._task.step(action)
            if reward >= 1:
                success = True
                reward *= self._reward_scale
            else:
                reward = 0.0
            # Process raw observation into usable format
            obs = self.extract_obs(obs)
            self._previous_obs_dict = obs
        except (IKError, ConfigurationPathError, InvalidActionError) as e:
            # Handle motion planning and action execution errors
            terminal = True
            reward = 0.0

            if isinstance(e, IKError):
                self._error_type_counts['IKError'] += 1
            elif isinstance(e, ConfigurationPathError):
                self._error_type_counts['ConfigurationPathError'] += 1
            elif isinstance(e, InvalidActionError):
                self._error_type_counts['InvalidActionError'] += 1

            self._last_exception = e

        # Prepare visualization and logging summaries
        summaries = []
        self._i += 1

        # Finalize episode recording if terminal or max length reached
        if ((terminal or self._i == self._episode_length) and
                self._record_current_episode):
            # Append success/failure indication frames
            self._append_final_frame(success)

            # Convert image list to video format (C, H, W)
            vid = np.array(self._recorded_images).transpose((0, 3, 1, 2))
            task_name = change_case(self._task._task.__class__.__name__)

            # Create video summary for monitoring
            summaries.append(VideoSummary(
                'episode_rollout_' + ('success' if success else 'fail') + f'/{task_name}',
                vid, fps=30))

            # error summary
            error_str = f"Errors - IK : {self._error_type_counts['IKError']}, " \
                        f"ConfigPath : {self._error_type_counts['ConfigurationPathError']}, " \
                        f"InvalidAction : {self._error_type_counts['InvalidActionError']}"
            if not success and self._last_exception is not None:
                error_str += f"\n Last Exception: {self._last_exception}"
                self._last_exception = None

            summaries.append(TextSummary('errors', f"Success: {success} | " + error_str))
        return Transition(obs, reward, terminal, summaries=summaries)

    def reset_to_demo(self, i, variation_number=-1):
        """Reset environment to a specific demonstration state.
        
        Args:
            i: Demo index to load
            variation_number: Specific task variation (-1 for default)
            
        Returns:
            Processed initial observation
        """
        # Task rotation logic (cyclic task switching)
        if self._episodes_this_task == self._swap_task_every:
            self._set_new_task()
            self._episodes_this_task = 0
        self._episodes_this_task += 1

        self._i = 0
        # super(CustomMultiTaskRLBenchEnv, self).reset()

        # if variation_number == -1:
        #     self._task.sample_variation()
        # else:
        #     self._task.set_variation(variation_number)

        # Load demonstration data
        self._task.set_variation(-1)  # Reset variation
        d = self._task.get_demos(
            1, live_demos=False, random_selection=False, from_episode_number=i)[0]

        # Configure environment with demo parameters
        self._task.set_variation(d.variation_number)
        _, obs = self._task.reset_to_demo(d)

        # Process observation and language goal
        self._lang_goal = self._task.get_task_descriptions()[0]
        self._previous_obs_dict = self.extract_obs(obs)

        # Configure recording parameters
        self._record_current_episode = (
                self.eval and self._episode_index % self._record_every_n == 0)
        self._episode_index += 1
        self._recorded_images.clear()  # Reset video buffer

        return self._previous_obs_dict


class CustomMultiTaskRLBenchEnv2(CustomMultiTaskRLBenchEnv):
    def __init__(self, *args, **kwargs):
        super(CustomMultiTaskRLBenchEnv2, self).__init__(*args, **kwargs)

    def reset(self) -> dict:
        super().reset()
        self._record_current_episode = (
            self.eval
            and self._record_every_n > 0
            and self._episode_index % self._record_every_n == 0
        )
        return self._previous_obs_dict

    def reset_to_demo(self, i, variation_number=-1):
        if self._episodes_this_task == self._swap_task_every:
            self._set_new_task()
            self._episodes_this_task = 0
        self._episodes_this_task += 1

        self._i = 0
        # self._task.set_variation(-1)

        if self._task_class_variation_idx != None:
            self._task.set_variation(0)
            self._task._task.task_path = self._task._task.name + f"_{str(self._task_class_variation_idx[self._active_task_id])}"
        else:
            self._task.set_variation(-1)

        d = self._task.get_demos(
            1, live_demos=False, random_selection=False, from_episode_number=i
        )[0]


        self._task.set_variation(d.variation_number)
        desc, obs = self._task.reset_to_demo(d)
        self._lang_goal = desc[0]

        self._previous_obs_dict = self.extract_obs(obs)
        self._record_current_episode = (
            self.eval
            and self._record_every_n > 0
            and self._episode_index % self._record_every_n == 0
        )
        self._episode_index += 1
        self._recorded_images.clear()

        return self._previous_obs_dict




        # # extract keypoints
        # episode_keypoints = keypoint_discovery(d)  # list of keypoint   [id0, id1, id2]
        
        
        # # 初始化数据存储列表
        # time_steps = []          # 时间步
        # joint_positions = []     # 各关节角度
        # joint_velocities = []    # 各关节速度
        # gripper_poses = []       # 末端执行器姿态（位置）
        # gripper_touch_forces = [] # 末端接触力

        # num_steps = len(d)
        # for i in range(num_steps):
        #     jv = d[i].joint_velocities
        #     jp = d[i].joint_positions
        #     jf = d[i].joint_forces

        #     go = d[i].gripper_open
        #     gp = d[i].gripper_pose
        #     gjp = d[i].gripper_joint_positions
        #     gtf = d[i].gripper_touch_forces

        #     # logger.info('num_steps: %s', str(i))
        #     # logger.info("joint_velocities: %s", str(jv))
        #     # logger.info("joint_positions: %s", str(jp))
        #     # # logger.info("joint_forces: %s", str(jf))
        #     # logger.info("gripper_open: %s", str(go))
        #     # logger.info("gripper_pose: %s", str(gp))
        #     # logger.info("gripper_joint_positions: %s", str(gjp))
        #     # logger.info("gripper_touch_forces: %s \n\n", str(gtf))

        #     # 存储数据
        #     time_steps.append(i)
        #     joint_positions.append(jp)
        #     joint_velocities.append(jv)
        #     gripper_poses.append([gp[0], gp[1], gp[2]])  # 假设gp是包含xyz的对象
        #     gripper_touch_forces.append(gtf)          # 假设gtf是力向量

        # # 转换为NumPy数组方便处理
        # joint_positions = np.array(joint_positions)
        # joint_velocities = np.array(joint_velocities)
        # gripper_poses = np.array(gripper_poses)
        # gripper_touch_forces = np.array(gripper_touch_forces)


        # # 如果时间步长不固定，可以从time_steps计算实际时间差
        # dt = 0.1  # 根据实际情况调整

        # # 计算末端执行器速度
        # gripper_velocities = np.zeros_like(gripper_poses)
        # gripper_velocities[1:-1] = (gripper_poses[2:] - gripper_poses[:-2]) / (2 * dt)  # 中心差分
        # gripper_velocities[0] = (gripper_poses[1] - gripper_poses[0]) / dt  # 前向差分
        # gripper_velocities[-1] = (gripper_poses[-1] - gripper_poses[-2]) / dt  # 后向差分

        # # 计算末端执行器加速度
        # gripper_accelerations = np.zeros_like(gripper_poses)
        # gripper_accelerations[1:-1] = (gripper_velocities[2:] - gripper_velocities[:-2]) / (2 * dt)  # 中心差分
        # gripper_accelerations[0] = (gripper_velocities[1] - gripper_velocities[0]) / dt  # 前向差分
        # gripper_accelerations[-1] = (gripper_velocities[-1] - gripper_velocities[-2]) / dt  # 后向差分

        # # 假设 gripper_accelerations 是 (N,3) 的数组，计算合加速度大小
        # accel_magnitude = np.linalg.norm(gripper_accelerations, axis=1)  # 合加速度大小
        
        # print('episode_keypoints_before:',episode_keypoints)
        # acc_keypoints = find_low_accel_segments(accel_magnitude)
        # episode_keypoints += acc_keypoints
        # episode_keypoints.sort()
        # print('episode_keypoints:',episode_keypoints)


        # # 创建带子图的画布
        # plt.figure(figsize=(12, 10))

        # # ---- 关节速度曲线 ----
        # # plt.subplot(3, 1, 1)
        # # for j in range(num_joints):
        # #     plt.plot(time_steps, joint_velocities[:, j], label=f'Joint {j+1}')
        # # plt.ylabel('Velocity (rad/s)')
        # # plt.title('Joint Velocities')
        # # plt.legend(loc='upper right')

        # # ---- 末端位置曲线 ----
        # # plt.subplot(3, 1, 1)
        # # plt.plot(time_steps, gripper_poses[:, 0], label='X')
        # # plt.plot(time_steps, gripper_poses[:, 1], label='Y')
        # # plt.plot(time_steps, gripper_poses[:, 2], label='Z')
        # # plt.ylabel('Position (m)')
        # # plt.title('End-Effector Position')
        # # plt.legend(loc='upper right')

        # # ---- 末端速度曲线 ----
        # plt.subplot(3, 1, 1)
        # plt.plot(time_steps, gripper_velocities[:, 0], label='X')
        # plt.plot(time_steps, gripper_velocities[:, 1], label='Y')
        # plt.plot(time_steps, gripper_velocities[:, 2], label='Z')
        # plt.ylabel('Velocity (m/s)')
        # plt.title('End-Effector Velocity')
        # plt.legend(loc='upper right')

        # # ---- 末端加速度曲线 ----
        # plt.subplot(3, 1, 2)
        # plt.plot(time_steps, gripper_accelerations[:, 0], label='X')
        # plt.plot(time_steps, gripper_accelerations[:, 1], label='Y')
        # plt.plot(time_steps, gripper_accelerations[:, 2], label='Z')
        # plt.ylabel('Acceleration (m/s2)')
        # plt.title('End-Effector Acceleration')
        # plt.legend(loc='upper right')

        # plt.subplot(3, 1, 3)
        # plt.plot(time_steps, accel_magnitude, label='accumulate')
        # plt.ylabel('Acceleration (m/s2)')
        # plt.title('End-Effector Acceleration')
        # plt.legend(loc='upper right')

        # # ---- 接触力曲线 ----
        # # plt.subplot(4, 1, 4)
        # # num_force_dims = 3 #gripper_touch_forces.shape[1]
        # # for dim in range(num_force_dims):
        # #     plt.plot(time_steps, gripper_touch_forces[:, dim], label=f'F_{["X","Y","Z"][dim]}')
        # # plt.xlabel('Time Step')
        # # plt.ylabel('Force (N)')
        # # plt.title('Contact Forces')
        # # plt.legend(loc='upper right')

        

        # # 调整布局并显示
        # plt.tight_layout()
        # plt.show()