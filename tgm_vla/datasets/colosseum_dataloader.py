
import os
import sys
import shutil
import torch
import clip
import numpy as np
from typing import List
import logging
import pickle

# from peract_colab.colosseum.utils import get_stored_demo
from yarr.utils.observation_type import ObservationElement
from rlbench.backend.observation import Observation
from rlbench.demo import Demo

from tgm_vla.libs.peract.helpers.demo_loading_utils import keypoint_discovery
from tgm_vla.libs.peract.helpers.utils import extract_obs
from tgm_vla.utils.rvt_utils import ForkedPdb
from tgm_vla.utils.peract_utils import (
    CAMERAS,
    SCENE_BOUNDS,
    EPISODE_FOLDER,
    VARIATION_DESCRIPTIONS_PKL,
    DEMO_AUGMENTATION_EVERY_N,
    ROTATION_RESOLUTION,
    VOXEL_SIZES,
    LOW_DIM_SIZE,
    IMAGE_SIZE,
)
from tgm_vla.datasets.replay_buffer import PyTorchReplayBuffer,ReplayElement, ReplayBuffer
from tgm_vla.datasets.uniform_replay_buffer import UniformReplayBuffer
from tgm_vla.datasets.replay_dataset import _get_action, _clip_encode_text
from tgm_vla.datasets.get_stored_demo import get_stored_demo


def create_replay_buffer(    
    batch_size: int,
    timesteps: int,
    disk_saving: bool,
    cameras: list,
    replay_size=3e5,
):
    
    # low_dim_state
    observation_elements = []
    observation_elements.append(
        ObservationElement("low_dim_state", (LOW_DIM_SIZE,), np.float32)
    )

    # rgb, depth, point cloud, intrinsics, extrinsics
    for cname in cameras:
        observation_elements.append(
            ObservationElement(
                "%s_rgb" % cname,
                (
                    3,
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                ),
                np.float32,
            )
        )
        observation_elements.append(
            ObservationElement(
                "%s_depth" % cname,
                (
                    1,
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                ),
                np.float32,
            )
        )
        # see pyrep/objects/vision_sensor.py on how pointclouds are extracted from depth frames
        observation_elements.append(
            ObservationElement(
                "%s_point_cloud" % cname,
                (
                    3,
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                ),
                np.float32,
            )
        )
        observation_elements.append(
            ObservationElement(
                "%s_camera_extrinsics" % cname,
                (
                    4,
                    4,
                ),
                np.float32,
            )
        )
        observation_elements.append(
            ObservationElement(
                "%s_camera_intrinsics" % cname,
                (
                    3,
                    3,
                ),
                np.float32,
            )
        )  
    
    rot_and_grip_indicies_size = 3 + 1
    gripper_pose_size = 7
    ignore_collisions_size = 1
    max_token_seq_len = 77
    lang_emb_dim = 512

    # discretized translation, discretized rotation, discrete ignore collision, 6-DoF gripper pose, and pre-trained language embeddings
    observation_elements.extend(
        [
            ReplayElement(
                "rot_grip_action_indicies", (rot_and_grip_indicies_size,), np.int32
            ),
            ReplayElement("ignore_collisions", (ignore_collisions_size,), np.int32),
            ReplayElement("gripper_pose", (gripper_pose_size,), np.float32),
            ReplayElement(
                "lang_goal_embs",
                (
                    max_token_seq_len,
                    lang_emb_dim,
                ),  # extracted from CLIP's language encoder
                np.float32,
            ),
            ReplayElement(
                "lang_goal", (1,), object
            ),  # language goal string for debugging and visualization
        ]
    )
    extra_replay_elements = [
        ReplayElement("demo", (), bool),
        ReplayElement("keypoint_idx", (), int),
        ReplayElement("episode_idx", (), int),
        ReplayElement("keypoint_frame", (), int),
        ReplayElement("next_keypoint_frame", (), int),
        ReplayElement("sample_frame", (), int),
        ReplayElement("initial_frame", (), int),
    ]

    replay_buffer = (
        UniformReplayBuffer(  # all tuples in the buffer have equal sample weighting
            disk_saving=disk_saving,
            batch_size=batch_size,
            timesteps=timesteps,
            replay_capacity=int(replay_size),
            action_shape=(8,),  # 3 translation + 4 rotation quaternion + 1 gripper open
            action_dtype=np.float32,
            reward_shape=(),
            reward_dtype=np.float32,
            update_horizon=1,
            observation_elements=observation_elements,
            extra_replay_elements=extra_replay_elements,
        )
    )
    return replay_buffer


# add individual data points to a replay
def add_keypoints_to_replay_buffer(
    replay: ReplayBuffer,
    task: str,
    task_replay_storage_folder: str,
    episode_idx: int,
    sample_frame: int,
    inital_obs: Observation,
    demo: Demo,
    episode_keypoints: List[int],
    colosseum_scene_bounds: List[float],
    voxel_sizes: List[int],
    rotation_resolution: int,
    crop_augmentation: bool,
    next_keypoint_idx: int,
    end_keypoint_idx: int,
    description: str = "",
    clip_model=None,
    device="cpu",
):
    prev_action = None
    obs = inital_obs
    initial_frame = sample_frame

    for k in range(
        next_keypoint_idx, end_keypoint_idx   #  loop in all the following keypoint
    ):  # confused here, it seems that there are many same samples in the replay
        keypoint = episode_keypoints[k]
        obs_tp1 = demo[keypoint]    # keypoint frame
        obs_tm1 = demo[max(0, keypoint - 1)]   # frame before keypoint
        (
            trans_indicies,
            rot_grip_indicies,
            ignore_collisions,
            action,
            attention_coordinates,
        ) = _get_action(         #  get keypoint action 
            obs_tp1,
            obs_tm1,
            colosseum_scene_bounds,
            voxel_sizes,
            rotation_resolution,
            crop_augmentation,
        )

        terminal = k == len(episode_keypoints) - 1    # if is the last keypoint, terminal
        reward = float(terminal) * 1.0 if terminal else 0

        obs_dict = extract_obs(      #  obs is the i_th frame
            obs,
            CAMERAS,
            t=k - next_keypoint_idx,     # t for calculate time, represent t_th keypoint
            prev_action=prev_action,
            episode_length=25,
        )
        tokens = clip.tokenize([description]).numpy()
        token_tensor = torch.from_numpy(tokens).to(device)
        with torch.no_grad():
            lang_feats, lang_embs = _clip_encode_text(clip_model, token_tensor)
        obs_dict["lang_goal_embs"] = lang_embs[0].float().detach().cpu().numpy()

        prev_action = np.copy(action)

        if k == 0:
            keypoint_frame = -1
        else:
            keypoint_frame = episode_keypoints[k - 1]
        others = {
            "demo": True,
            "keypoint_idx": k,
            "episode_idx": episode_idx,
            "keypoint_frame": keypoint_frame,
            "next_keypoint_frame": keypoint,
            "sample_frame": sample_frame,
            "initial_frame": initial_frame,
        }

        final_obs = {
            "rot_grip_action_indicies": rot_grip_indicies,  # rot + grip: 3+1
            "gripper_pose": obs_tp1.gripper_pose,   # 3+4
            "lang_goal": np.array([description], dtype=object),
        }

        others.update(final_obs)
        others.update(obs_dict)

        timeout = False
        replay.add(
            task,
            task_replay_storage_folder,
            action,
            reward,
            terminal,
            timeout,
            **others
        )
        obs = obs_tp1
        sample_frame = keypoint


def fill_replay_buffer(
    replay: ReplayBuffer,
    task: str,
    task_replay_storage_folder: str,
    start_idx: int,
    num_demos: int,
    demo_augmentation: bool,
    demo_augmentation_every_n: int, # 10
    cameras: List[str],
    colosseum_scene_bounds: List[float],  # AKA: DEPTH0_BOUNDS
    voxel_sizes: List[int],
    rotation_resolution: int,
    crop_augmentation: bool,
    data_path: str,
    episode_folder: str,
    variation_desriptions_pkl: str,
    rank,
    clip_model=None,
    device="cpu",
    only_key_sample=False,
    aug_steps=1,
):

    disk_exist = False
    if replay._disk_saving:
        if os.path.exists(task_replay_storage_folder):
            if rank == 0:
                print(
                    "[Info] Replay dataset already exists in the disk: {}".format(
                        task_replay_storage_folder
                    ),
                    flush=True,
                )
            disk_exist = True
        else:
            logging.info("\t saving to disk: %s", task_replay_storage_folder)
            os.makedirs(task_replay_storage_folder, exist_ok=True)

    if disk_exist:
        replay.recover_from_disk(task, task_replay_storage_folder)
    else:
        print("Filling replay ...:", task)
        for d_idx in range(start_idx, start_idx + num_demos):

            print("Filling demo %d" % d_idx)
            demo = get_stored_demo(data_path=data_path, index=d_idx)

            # get language goal from disk
            varation_descs_pkl_file = os.path.join(
                data_path, episode_folder % d_idx, variation_desriptions_pkl
            )
            with open(varation_descs_pkl_file, "rb") as f:
                descs = pickle.load(f)

            # extract keypoints
            episode_keypoints = keypoint_discovery(demo)  # list of keypoint   [id0, id1, id2]
            episode_keypoints = [x for x in episode_keypoints if x > 10]

            if task == "open_drawer":
                episode_keypoints[-1] -= episode_keypoints[-1]//10 - 2
            elif task == "empty_dishwasher":
                episode_keypoints.insert(2, episode_keypoints[1] + 20)
                episode_keypoints.insert(5, (episode_keypoints[4] + episode_keypoints[5]) // 2 )

                if len(episode_keypoints) == 15:
                    vector1 = np.array([0.0,0.0,0.0])
                    vector2 = np.array([0.0,0.0,0.0])
                    vector1[:2] = demo[episode_keypoints[5]].gripper_pose[:2] - demo[episode_keypoints[4]].gripper_pose[:2]
                    vector2[:2] = demo[episode_keypoints[10]].gripper_pose[:2] - demo[episode_keypoints[9]].gripper_pose[:2]
                    demo[episode_keypoints[5]].gripper_pose[:3] += vector2 * 0.5 if np.abs(vector1).sum() < 0.25 else np.array([0.0,0.0,0.0])
                    demo[episode_keypoints[11]].gripper_pose[:3] += vector2 * 0.5
                    print("vector1: ", vector1)
                    print("vector2: ", vector2)
                    idx = episode_keypoints[6]
                    demo[idx].gripper_pose[2] += 0.05
                    print("demo[6].ignore_collisions: ",demo[idx].ignore_collisions)
                    demo[idx].ignore_collisions = 1.0

                    idx = episode_keypoints[5]
                    print("demo[5].ignore_collisions: ",demo[idx].ignore_collisions)
                    demo[idx].ignore_collisions = 0.0

                idx = episode_keypoints[8]
                demo[idx].gripper_open = 1.0
                demo_augmentation_every_n = 20
                aug_steps = 2

            elif task == "wipe_desk":
                grasp_keypoints = episode_keypoints[:3]
                wipe_keypoints = keypoint_discovery(demo, stopping_delta=0.5)
                wipe_keypoints = [x for x in wipe_keypoints if x > grasp_keypoints[-1] + 10]
                episode_keypoints = grasp_keypoints + wipe_keypoints[:-1]

            elif task == "move_hanger":
                episode_keypoints.insert(3, (episode_keypoints[2] + episode_keypoints[3]) // 2 )
                for idx in episode_keypoints[-2:]:
                    demo[idx].gripper_pose[:3] += [0, 0.02, 0.015]

            elif task == "hockey":
                grasp_keypoints = episode_keypoints[:4]
                hit_keypoints = keypoint_discovery(demo, stopping_delta=0.5)
                hit_keypoints = [x for x in hit_keypoints if x > grasp_keypoints[-1] + 10]
                episode_keypoints = grasp_keypoints + hit_keypoints[:-1]
                for idx in episode_keypoints[3:]:
                    demo[idx].gripper_pose[2] += 0.008

            
            print(f" episode_{d_idx}: {episode_keypoints}")
            print('')
            next_keypoint_idx = 0
            
            i = 0
            initial_obs = demo[i]
            desc = descs[0]
            
            if only_key_sample:
                add_keypoints_to_replay_buffer(
                        replay,
                        task,
                        task_replay_storage_folder,
                        d_idx,
                        0,
                        initial_obs,
                        demo,
                        episode_keypoints,
                        colosseum_scene_bounds,
                        voxel_sizes,
                        rotation_resolution,
                        crop_augmentation,
                        next_keypoint_idx=next_keypoint_idx,
                        end_keypoint_idx=len(episode_keypoints),
                        description=desc,
                        clip_model=clip_model,
                        device=device,
                        # is_final=False,
                )
            else:
                # demo_augmentation_every_n = 5 #(len(demo)%100 + 1) * 10
                for i in range(10, len(demo) - 1):
                    if not demo_augmentation and i > 0:
                        break
                    if i % demo_augmentation_every_n != 0:  # choose only every n-th frame 10
                        continue
                    
                    # if our starting point is past one of the keypoints, then remove it
                    while (
                        next_keypoint_idx < len(episode_keypoints)
                        and i >= episode_keypoints[next_keypoint_idx]
                    ):
                        next_keypoint_idx += 1
                    if next_keypoint_idx == len(episode_keypoints):
                        break
                    # end_keypoint_idx = min(next_keypoint_idx+2, len(episode_keypoints))
                    if episode_keypoints[next_keypoint_idx] - i <= demo_augmentation_every_n:
                        continue
                    
                    # print("i : next_key_idx  ", i, ":", episode_keypoints[next_keypoint_idx])
                    
                    initial_obs = demo[i]
                    desc = descs[0]
                    add_keypoints_to_replay_buffer(
                        replay,
                        task,
                        task_replay_storage_folder,
                        d_idx,
                        i,
                        initial_obs,
                        demo,
                        episode_keypoints,
                        colosseum_scene_bounds,
                        voxel_sizes,
                        rotation_resolution,
                        crop_augmentation,
                        next_keypoint_idx=next_keypoint_idx,
                        end_keypoint_idx=min(next_keypoint_idx+aug_steps, len(episode_keypoints)),
                        description=desc,
                        clip_model=clip_model,
                        device=device,
                    )

        # save TERMINAL info in replay_info.npy
        task_idx = replay._task_index[task]
        with open(
            os.path.join(task_replay_storage_folder, "replay_info.npy"), "wb"
        ) as fp:
            np.save(
                fp,
                replay._store["terminal"][
                    replay._task_replay_start_index[
                        task_idx
                    ] : replay._task_replay_start_index[task_idx]
                    + replay._task_add_count[task_idx].value
                ],
            )

        print("Replay filled with demos.")


def get_colosseum_dataset(
    tasks,
    BATCH_SIZE_TRAIN,
    TRAIN_REPLAY_STORAGE_DIR,
    DATA_FOLDER,
    NUM_TRAIN,
    refresh_replay,
    device,
    num_workers,
    rank,
    sample_distribution_mode="transition_uniform",
    only_key_sample=False,
):

    train_replay_buffer = create_replay_buffer(
        batch_size=BATCH_SIZE_TRAIN,
        timesteps=1,
        disk_saving=True,
        cameras=CAMERAS,
        # voxel_sizes=VOXEL_SIZES,
    )

    # load pre-trained language model
    try:
        clip_model, _ = clip.load("RN50", device="cpu")  # CLIP-ResNet50
        clip_model = clip_model.to(device)
        clip_model.eval()
    except RuntimeError:
        print("WARNING: Setting Clip to None. Will not work if replay not on disk.")
        clip_model = None

    for task in tasks:  # for each task
        # print("---- Preparing the data for {} task ----".format(task), flush=True)
        EPISODES_FOLDER_TRAIN = f"train/{task}/all_variations/episodes"
        data_path_train = os.path.join(DATA_FOLDER, EPISODES_FOLDER_TRAIN)
        train_replay_storage_folder = f"{TRAIN_REPLAY_STORAGE_DIR}/{task}"

        # if refresh_replay, then remove the existing replay data folder
        if refresh_replay:
            print("[Info] Remove exisitng replay dataset as requested.", flush=True)
            if os.path.exists(train_replay_storage_folder) and os.path.isdir(
                train_replay_storage_folder
            ):
                shutil.rmtree(train_replay_storage_folder)
                print(f"remove {train_replay_storage_folder}")

        # print("----- Train Buffer -----")
        fill_replay_buffer(
            replay=train_replay_buffer,
            task=task,
            task_replay_storage_folder=train_replay_storage_folder,
            start_idx=0,
            num_demos=NUM_TRAIN,
            demo_augmentation=True,
            demo_augmentation_every_n=DEMO_AUGMENTATION_EVERY_N,
            cameras=CAMERAS,
            colosseum_scene_bounds=SCENE_BOUNDS,
            voxel_sizes=VOXEL_SIZES,
            rotation_resolution=ROTATION_RESOLUTION,
            crop_augmentation=False,
            data_path=data_path_train,
            episode_folder=EPISODE_FOLDER,
            variation_desriptions_pkl=VARIATION_DESCRIPTIONS_PKL,
            clip_model=clip_model,
            device=device,
            rank=rank,
            only_key_sample=only_key_sample,
        )

    # delete the CLIP model since we have already extracted language features
    del clip_model
    with torch.cuda.device(device):
        torch.cuda.empty_cache()

    # wrap buffer with PyTorch dataset and make iterator
    train_wrapped_replay = PyTorchReplayBuffer(
        train_replay_buffer,
        sample_mode="random",
        num_workers=num_workers,
        sample_distribution_mode=sample_distribution_mode,
    )
    train_dataset = train_wrapped_replay.dataset()

    return train_dataset


