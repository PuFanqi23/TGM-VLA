import logging
from typing import List

import numpy as np
from rlbench.demo import Demo


def find_low_accel_segments(demo, threshold=0.05, min_length=10):
    """
    找出所有连续低加速度片段
    参数:
        accel_data: 加速度绝对值数组
        threshold: 加速度阈值
        min_length: 最小连续帧数
    返回:
        List[tuple], 每个tuple为(start_index, end_index)
    """
    gripper_poses = []       # 末端执行器姿态（位置）
    for i in range(len(demo)):
        gp = demo[i].gripper_pose
        gripper_poses.append([gp[0], gp[1], gp[2]])  # gp是包含xyz的对象
    gripper_poses = np.array(gripper_poses)

    dt = 0.1  # 根据实际情况调整
    # 计算末端执行器速度
    gripper_velocities = np.zeros_like(gripper_poses)
    gripper_velocities[1:-1] = (gripper_poses[2:] - gripper_poses[:-2]) / (2 * dt)  # 中心差分
    gripper_velocities[0] = (gripper_poses[1] - gripper_poses[0]) / dt  # 前向差分
    gripper_velocities[-1] = (gripper_poses[-1] - gripper_poses[-2]) / dt  # 后向差分

    # 计算末端执行器加速度
    gripper_accelerations = np.zeros_like(gripper_poses)
    gripper_accelerations[1:-1] = (gripper_velocities[2:] - gripper_velocities[:-2]) / (2 * dt)  # 中心差分
    gripper_accelerations[0] = (gripper_velocities[1] - gripper_velocities[0]) / dt  # 前向差分
    gripper_accelerations[-1] = (gripper_velocities[-1] - gripper_velocities[-2]) / dt  # 后向差分

    # 假设 gripper_accelerations 是 (N,3) 的数组，计算合加速度大小
    accel_data = np.linalg.norm(gripper_accelerations, axis=1)  # 合加速度大小

    segments = []
    start = None
    
    for i, accel in enumerate(accel_data):
        # 当前帧满足条件
        if accel < threshold:
            if start is None:  # 开始新片段
                start = i
        # 当前帧不满足条件
        else:
            if start is not None:  # 结束当前片段
                if i - start >= min_length:  # 检查长度
                    segments.append((start, i-1))
                start = None
    
    # 检查最后一段
    if start is not None and len(accel_data) - start >= min_length:
        segments.append((start, len(accel_data)-1))
    
    return [(start + end) // 2 for start, end in segments]


def _is_stopped(demo, i, obs, stopped_buffer, delta=0.1):
    next_is_not_final = i == (len(demo) - 2)
    gripper_state_no_change = (
            i < (len(demo) - 2) and
            (obs.gripper_open == demo[i + 1].gripper_open and
             obs.gripper_open == demo[i - 1].gripper_open and
             demo[i - 2].gripper_open == demo[i - 1].gripper_open))
    small_delta = np.allclose(obs.joint_velocities, 0, atol=delta)
    stopped = (stopped_buffer <= 0 and small_delta and
               (not next_is_not_final) and gripper_state_no_change)
    return stopped


def keypoint_discovery(demo: Demo,
                       stopping_delta=0.1,
                       method='heuristic') -> List[int]:
    episode_keypoints = []
    if method == 'heuristic':
        prev_gripper_open = demo[0].gripper_open
        stopped_buffer = 0
        for i, obs in enumerate(demo):
            stopped = _is_stopped(demo, i, obs, stopped_buffer, stopping_delta)
            stopped_buffer = 4 if stopped else stopped_buffer - 1
            # If change in gripper, or end of episode.
            last = i == (len(demo) - 1)
            if i != 0 and (obs.gripper_open != prev_gripper_open or
                           last or stopped):
                episode_keypoints.append(i)
            prev_gripper_open = obs.gripper_open

            # if obs.gripper_open != prev_gripper_open:
            #     if i-5 >= 0:
            #         episode_keypoints.append(i-5)
                # if i+5 < len(demo):
                #     episode_keypoints.append(i+5)

        if len(episode_keypoints) > 1 and (episode_keypoints[-1] - 1) == \
                episode_keypoints[-2]:
            episode_keypoints.pop(-2)

        # acc_keypoints = find_low_accel_segments(demo)
        # episode_keypoints += acc_keypoints
        # episode_keypoints.sort()

        logging.debug('Found %d keypoints.' % len(episode_keypoints),
                      episode_keypoints)
        
        return episode_keypoints

    elif method == 'random':
        # Randomly select keypoints.
        episode_keypoints = np.random.choice(
            range(len(demo)),
            size=20,
            replace=False)
        episode_keypoints.sort()
        return episode_keypoints

    elif method == 'fixed_interval':
        # Fixed interval.
        episode_keypoints = []
        segment_length = len(demo) // 20
        for i in range(0, len(demo), segment_length):
            episode_keypoints.append(i)
        return episode_keypoints

    else:
        raise NotImplementedError


# find minimum difference between any two elements in list
def find_minimum_difference(lst):
    minimum = lst[-1]
    for i in range(1, len(lst)):
        if lst[i] - lst[i - 1] < minimum:
            minimum = lst[i] - lst[i - 1]
    return minimum