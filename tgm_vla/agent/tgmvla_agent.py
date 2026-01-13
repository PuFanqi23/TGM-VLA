import clip
import torch
import numpy as np
import random
import torch.nn as nn
import bitsandbytes as bnb

from torch.cuda.amp import autocast, GradScaler
from torch.nn.parallel.distributed import DistributedDataParallel
from torch.optim.lr_scheduler import CosineAnnealingLR

import peract_colab.arm.utils as arm_utils
import tgm_vla.utils.peract_utils as peract_utils
import tgm_vla.utils.rvt_utils as rvt_utils

from peract_colab.arm.optim.lamb import Lamb
from yarr.agents.agent import ActResult

from tgm_vla.network.augmentation import apply_se3_aug_con, aug_utils
from tgm_vla.utils.dataset import _clip_encode_text
from tgm_vla.utils.lr_sched_utils import GradualWarmupScheduler
from tgm_vla.utils.agent_utils import manage_eval_log, manage_loss_log, place_pc_in_cube, generate_hm_from_pt
# from tgm_vla.network.visualizer import pcd_visualize


import torch.nn.functional as F
import cv2


class TGMVLA_Agent:
    def __init__(
        self,
        network: nn.Module,
        num_rotation_classes: int,
        stage_two: bool,
        add_lang: bool,
        amp: bool,
        bnb: bool,
        move_pc_in_bound: bool,
        lr: float = 0.0001,
        lr_cos_dec: bool = False,
        cos_dec_max_step: int = 60000,
        warmup_steps: int = 0,
        image_resolution: list = None,
        lambda_weight_l2: float = 0.0,
        transform_augmentation: bool = True,
        transform_augmentation_xyz: list = [0.1, 0.1, 0.1],
        transform_augmentation_rpy: list = [0.0, 0.0, 20.0],
        intra_mixup_rate: float = 0.4,
        cross_mixup_rate: float = 0.5,
        place_with_mean: bool = True,
        transform_augmentation_rot_resolution: int = 5,
        optimizer_type: str = "lamb",
        gt_hm_sigma: float = 1.5,
        img_aug: bool = False,
        add_rgc_loss: bool = False,
        scene_bounds: list = peract_utils.SCENE_BOUNDS,
        cameras: list = peract_utils.CAMERAS,
        rot_ver: int = 0,
        rot_x_y_aug: int = 2,
        log_dir="",
        action_horizon=None,
    ):
        # Core components
        self._network = network
        self._num_rotation_classes = num_rotation_classes
        self._rotation_resolution = 360 / self._num_rotation_classes
        self._lr = lr
        self._image_resolution = image_resolution
        self._lambda_weight_l2 = lambda_weight_l2

        # Augmentation configuration
        self._transform_augmentation = transform_augmentation
        self._place_with_mean = place_with_mean
        self._transform_augmentation_xyz = torch.from_numpy(
            np.array(transform_augmentation_xyz)
        )
        self._transform_augmentation_rpy = transform_augmentation_rpy
        self._transform_augmentation_rot_resolution = (
            transform_augmentation_rot_resolution
        )
        self.inra_mixup_rate = intra_mixup_rate
        self.cross_mixup_rate = cross_mixup_rate

        # Optimization setup
        self._optimizer_type = optimizer_type
        self.gt_hm_sigma = gt_hm_sigma
        self.img_aug = img_aug
        self.add_rgc_loss = add_rgc_loss
        self.amp = amp  # Automatic Mixed Precision
        self.bnb = bnb  # Bits-and-Bytes quantization
        self.stage_two = stage_two  # Fine-tuning stage flag
        self.add_lang = add_lang  # Language integration

        # Logging and scheduling
        self.log_dir = log_dir
        self.warmup_steps = warmup_steps
        self.lr_cos_dec = lr_cos_dec
        self.cos_dec_max_step = cos_dec_max_step

        # Scene configuration
        self.scene_bounds = scene_bounds
        self.cameras = cameras
        self.move_pc_in_bound = move_pc_in_bound

        # Rotation prediction parameters
        self.rot_ver = rot_ver
        self.rot_x_y_aug = rot_x_y_aug

        # Loss function
        self._cross_entropy_loss = nn.CrossEntropyLoss(reduction="none")
        self.smooth_l1 = nn.SmoothL1Loss(reduction="none") 

        # Network module handling
        if isinstance(self._network, DistributedDataParallel):
            self._net_mod = self._network.module
        else:
            self._net_mod = self._network

        # Derived rotation parameters
        self.num_all_rot = self._num_rotation_classes * 3
        
        # Precision management
        self.scaler = GradScaler(enabled=self.amp)
        
        # Action configuration
        self.action_horizon = action_horizon


    def build(self, training: bool, device: torch.device = None):
        self._training = training
        self._device = device

        sam_mem_params = []
        upsample_params = []
        
        for name, param in self._network.named_parameters():
            if "sam" in name and "image encoder" not in name:
                sam_mem_params.append(param)
            elif "up0" in name:
                upsample_params.append(param)

        if self._optimizer_type == "lamb":
            if self.bnb:
                print("Using 8-Bit Optimizer")
                self._optimizer = bnb.optim.LAMB(
                    self._network.parameters(),
                    lr=self._lr,
                    weight_decay=self._lambda_weight_l2,
                    betas=(0.9, 0.999),
                )
        else:
            raise Exception("Unknown optimizer")

        # Set up learning rate scheduler
        after_scheduler = CosineAnnealingLR(
            self._optimizer,
            T_max=self.cos_dec_max_step,
            eta_min=self._lr / 100,  # mininum lr
        )
        # print(self.cos_dec_max_step)
        self._lr_sched = GradualWarmupScheduler(
            self._optimizer,
            multiplier=1,
            total_epoch=self.warmup_steps,
            after_scheduler=after_scheduler,
        )

    def load_clip(self):
        # Load CLIP model and set to evaluation mode
        self.clip_model, self.clip_preprocess = clip.load("RN50", device=self._device)
        self.clip_model.eval()

    def unload_clip(self):
        # Release CLIP model and free GPU memory
        del self.clip_model
        del self.clip_preprocess
        with torch.cuda.device(self._device):
            torch.cuda.empty_cache()

    # copied from per-act and removed the translation part
    def _get_one_hot_expert_actions(
        self,
        batch_size,
        action_rot,
        action_grip,
        action_ignore_collisions,
        device,
    ):
        """Convert expert actions to one-hot encoding.

        :param batch_size: Number of samples in the batch
        :param action_rot: Rotation quaternions (shape: [bs, 4])
        :param action_grip: Grip actions (shape: [bs])
        :param action_ignore_collisions: Collision ignore flags (shape: [bs])
        :param device: Device for tensor storage
        """
        bs = batch_size
        assert action_rot.shape == (bs, 4)
        assert action_grip.shape == (bs,), (action_grip, bs)

        # Initialize one-hot tensors for different action types
        action_rot_x_one_hot = torch.zeros(
            (bs, self._num_rotation_classes), dtype=int, device=device
        )
        action_rot_y_one_hot = torch.zeros(
            (bs, self._num_rotation_classes), dtype=int, device=device
        )
        action_rot_z_one_hot = torch.zeros(
            (bs, self._num_rotation_classes), dtype=int, device=device
        )
        action_grip_one_hot = torch.zeros((bs, 2), dtype=int, device=device)
        action_collision_one_hot = torch.zeros((bs, 2), dtype=int, device=device)

        # fill one-hots
        for b in range(bs):
            gt_rot = action_rot[b]
            gt_rot = aug_utils.quaternion_to_discrete_euler(
                gt_rot, self._rotation_resolution
            )
            action_rot_x_one_hot[b, gt_rot[0]] = 1
            action_rot_y_one_hot[b, gt_rot[1]] = 1
            action_rot_z_one_hot[b, gt_rot[2]] = 1

            # grip
            gt_grip = action_grip[b]
            action_grip_one_hot[b, gt_grip] = 1

            # ignore collision
            gt_ignore_collisions = action_ignore_collisions[b, :]
            action_collision_one_hot[b, gt_ignore_collisions[0]] = 1

        return (
            action_rot_x_one_hot,
            action_rot_y_one_hot,
            action_rot_z_one_hot,
            action_grip_one_hot,
            action_collision_one_hot,
        )
    
    def modified_collision(self, ignore_collisions, tasks):
        for i, task in enumerate(tasks):
            if task in ["open_drawer", "turn_tap", "place_wine_at_rack_location"]:
                ignore_collisions[i] = 0
            elif task in ["slide_block_to_color_target", "slide_block_to_target"]:
                ignore_collisions[i] = 1

        return ignore_collisions
    
    def update(
        self,
        replay_sample: dict,      # Batch of experience sampled from replay buffer
        backprop: bool = True,    # Flag to enable gradient computation/backprop
        eval_log: bool = False,   # Flag to enable evaluation metrics logging
        reset_log: bool = False,  # Flag to reset metric accumulators
    ) -> dict:

        # Validate input tensor shapes
        assert replay_sample["rot_grip_action_indicies"].shape[1:] == (1, 4)
        assert replay_sample["ignore_collisions"].shape[1:] == (1, 1)
        assert replay_sample["gripper_pose"].shape[1:] == (1, 7)
        assert replay_sample["lang_goal_embs"].shape[1:] == (1, 77, 512)
        assert replay_sample["low_dim_state"].shape[1:] == (
            1, self._net_mod.proprio_dim,
        ) # (1, 4)

        # Extract action components from batch
        action_rot_grip = replay_sample["rot_grip_action_indicies"][:, -1].int()
        action_ignore_collisions = replay_sample["ignore_collisions"][:, -1].int()  
        action_gripper_pose = replay_sample["gripper_pose"][:, -1]  
        
        # Decompose gripper pose into components
        action_trans_con = action_gripper_pose[:, 0:3]  # Translation (x,y,z)
        action_rot = action_gripper_pose[:, 3:7]  # Rotation quaternion (x,y,z,w)
        action_grip = action_rot_grip[:, -1]  # Grip state (b,)

        # Extract other inputs
        lang_goal_embs = replay_sample["lang_goal_embs"][:, -1].float()
        tasks = replay_sample["tasks"]

        proprio = torch.cat(torch.split(replay_sample["low_dim_state"], 1, dim=1), dim=2).squeeze(1)
        return_out = {}

        # Preprocess observations 
        # CAMERAS = ["front", "left_shoulder", "right_shoulder", "wrist"]
        obs, pcd = peract_utils._preprocess_inputs(replay_sample, self.cameras) 

        # Modify collision flags based on task type
        action_ignore_collisions = self.modified_collision(action_ignore_collisions, tasks)

        intra_mixup_flag = [True if random.random() < self.inra_mixup_rate else False for _ in range(len(tasks)) ]
        cross_mixup_flag = [True if random.random() < self.cross_mixup_rate else False for _ in range(len(tasks)) ]

        # Data augmentation block
        with torch.no_grad():
            # Extract point cloud and image features
            pc, img_feat = rvt_utils.get_pc_img_feat(obs, pcd)
            
            ori_pc = pc
            ori_img_feat = img_feat
            ori_action_trans_con = action_trans_con
            ori_action_rot = action_rot

            # Apply SE(3) transformations if augmentation enabled
            if self._transform_augmentation and backprop:
                action_trans_con, action_rot, pc = apply_se3_aug_con(
                    pcd=pc,
                    action_gripper_pose=action_gripper_pose,
                    bounds=torch.tensor(self.scene_bounds),
                    trans_aug_range=torch.tensor(self._transform_augmentation_xyz),
                    rot_aug_range=torch.tensor(self._transform_augmentation_rpy),
                )
                
                # Convert back to tensors
                action_trans_con = torch.tensor(action_trans_con).to(pc.device)
                action_rot = torch.tensor(action_rot).to(pc.device)

        
            # Normalize quaternion rotations
            # TODO: vectorize
            action_rot = action_rot.cpu().numpy()
            for i, _action_rot in enumerate(action_rot):
                _action_rot = aug_utils.normalize_quaternion(_action_rot)
                if _action_rot[-1] < 0:  # Enforce positive real component
                    _action_rot = -_action_rot
                action_rot[i] = _action_rot

            # Process point cloud
            # Move point cloud within scene boundaries
            pc, img_feat = rvt_utils.move_pc_in_bound(
                pc, img_feat, self.scene_bounds, no_op=not self.move_pc_in_bound
            )

            ori_pc, ori_img_feat = rvt_utils.move_pc_in_bound(
                ori_pc, ori_img_feat, self.scene_bounds, no_op=not self.move_pc_in_bound
            )

            # Compute local waypoints
            wpt = [x[:3] for x in action_trans_con]
            wpt_local = []
            rev_trans = []

            # Compute original local waypoints
            ori_wpt = [x[:3] for x in ori_action_trans_con]
            ori_wpt_local = []
            ori_rev_trans = []

            # Transform waypoints to local cube coordinates
            for _pc, _wpt in zip(pc, wpt):
                a, b = place_pc_in_cube(
                    _pc,
                    _wpt,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )
                wpt_local.append(a.unsqueeze(0))
                rev_trans.append(b)

            wpt_local = torch.cat(wpt_local, axis=0)

            # Transform original waypoints to local cube coordinates
            for _ori_pc, _ori_wpt in zip(ori_pc, ori_wpt):
                a, b = place_pc_in_cube(
                    _ori_pc,
                    _ori_wpt,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )
                ori_wpt_local.append(a.unsqueeze(0))
                ori_rev_trans.append(b)

            ori_wpt_local = torch.cat(ori_wpt_local, axis=0)

            # Process full point clouds 
            # TODO: Vectorize
            pc = [
                place_pc_in_cube(
                    _pc,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )[0]
                for _pc in pc
            ]

            ori_pc = [
                place_pc_in_cube(
                    _ori_pc,
                    with_mean_or_bounds=self._place_with_mean,
                    scene_bounds=None if self._place_with_mean else self.scene_bounds,
                )[0]
                for _ori_pc in ori_pc
            ]

            # Mixup
            for i, pc_ in enumerate(pc):
                if cross_mixup_flag[i]:
                    cnt = 0
                    while cnt < 5:
                        cnt += 1
                        random_index = random.randint(0, len(tasks)-1)
                        if tasks[i] != tasks[random_index]: #and not cross_mixup_flag[random_index]:
                            break
                    if cnt < 5:
                        pc[i] = torch.cat([pc[i], pc[random_index]], dim=0)
                        img_feat[i] = torch.cat([img_feat[i], img_feat[random_index]], dim=0)

                    # pcd_visualize(pc[i], img_feat[i])

            for i, pc_ in enumerate(pc):
                if intra_mixup_flag[i] and not cross_mixup_flag[i]:
                    pc[i] = torch.cat([pc[i], ori_pc[i]], dim=0)
                    img_feat[i] = torch.cat([img_feat[i], ori_img_feat[i]], dim=0)

                    # pcd_visualize(pc[i], img_feat[i])


            # Configure image augmentation
            bs = len(pc)
            nc = self._net_mod.num_img  # Number of cameras
            h = w = self._net_mod.img_size  # Image dimensions
            img_aug = self.img_aug if backprop and (self.img_aug != 0) else 0
            dyn_cam_info = None  # Placeholder for dynamic camera info


        # Network forward pass 
        with autocast(enabled=self.amp):  # Automatic mixed precision
            # Convert expert actions to one-hot encoding
            (
                action_rot_x_one_hot,
                action_rot_y_one_hot,
                action_rot_z_one_hot,
                action_grip_one_hot,  # (bs, 2)
                action_collision_one_hot,  # (bs, 2)
            ) = self._get_one_hot_expert_actions(
                bs, action_rot, action_grip, action_ignore_collisions, device=self._device
            )

            # Handle rotation augmentation
            rot_x_y = None
            if self.rot_ver == 1:
                rot_x_y = torch.cat(
                    [
                        action_rot_x_one_hot.argmax(dim=-1, keepdim=True),
                        action_rot_y_one_hot.argmax(dim=-1, keepdim=True),
                    ],
                    dim=-1,
                )

                # Apply rotation jitter augmentation
                if self.rot_x_y_aug != 0:
                    # add random interger between -rot_x_y_aug and rot_x_y_aug to rot_x_y
                    rot_x_y += torch.randint(
                        -self.rot_x_y_aug, self.rot_x_y_aug, size=rot_x_y.shape
                    ).to(rot_x_y.device)
                    rot_x_y %= self._num_rotation_classes

            # mixup_args = [ori_pc, ori_img_feat, ori_wpt_local]
            out = self._network(
                pc=pc,
                img_feat=img_feat,
                proprio=proprio,
                lang_emb=lang_goal_embs,
                img_aug=img_aug,
                wpt_local=wpt_local if self._network.training else None,
                rot_x_y=rot_x_y,
                tasks=tasks,
            )

            # Decode network outputs
            q_trans, rot_q, grip_q, collision_q, y_q, pts = self.get_q(
                out, dims=(bs, nc, h, w)
            )

            action_trans = self.get_action_trans(
                wpt_local, pts, out, dyn_cam_info, dims=(bs, nc, h, w)
            )

            
            mixup_action_trans = self.get_mixup_action_trans(wpt_local, ori_wpt_local, dyn_cam_info, dims=(bs, nc, h, w))
            # print("mixup_action_trans: ", mixup_action_trans.shape)
            for i in range(bs):
                if intra_mixup_flag[i] and not cross_mixup_flag[i]:
                    action_trans[i][:, :3] = mixup_action_trans[i][:, :3]
            # print("mixup_action_trans: ",mixup_action_trans.shape)


        # Loss computation and backpropagation
        loss_log = {}
        if backprop:
            with autocast(enabled=self.amp):
                # Compute cross-entropy losses
                trans_loss = self._cross_entropy_loss(q_trans, action_trans).mean()
                # print('cross_entropy_loss: ',trans_loss)
                
                rot_loss_x = rot_loss_y = rot_loss_z = 0.0
                grip_loss = 0.0
                collision_loss = 0.0
                if self.add_rgc_loss:
                    # Rotation losses
                    rot_loss_x = self._cross_entropy_loss(
                        rot_q[:,
                            0 * self._num_rotation_classes : 1 * self._num_rotation_classes,
                        ], action_rot_x_one_hot.argmax(-1),
                    ).mean()

                    rot_loss_y = self._cross_entropy_loss(
                        rot_q[:,
                            1 * self._num_rotation_classes : 2 * self._num_rotation_classes,
                        ], action_rot_y_one_hot.argmax(-1),
                    ).mean()

                    rot_loss_z = self._cross_entropy_loss(
                        rot_q[:,
                            2 * self._num_rotation_classes : 3 * self._num_rotation_classes,
                        ], action_rot_z_one_hot.argmax(-1),
                    ).mean()

                    # Gripper and collision losses
                    grip_loss = self._cross_entropy_loss(
                        grip_q,
                        action_grip_one_hot.argmax(-1),
                    ).mean()

                    collision_loss = self._cross_entropy_loss(
                        collision_q, action_collision_one_hot.argmax(-1)
                    ).mean()

                # Total loss composition
                total_loss = (
                    trans_loss
                    + rot_loss_x
                    + rot_loss_y
                    + rot_loss_z
                    + grip_loss
                    + collision_loss
                )


            # Optimization step
            self._optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(total_loss).backward()

            self.scaler.step(self._optimizer)
            self.scaler.update()
            self._lr_sched.step()

            # Log training metrics
            loss_log = {
                "total_loss": total_loss.item(),
                "trans_loss": trans_loss.item(),
                "rot_loss_x": rot_loss_x.item(),
                "rot_loss_y": rot_loss_y.item(),
                "rot_loss_z": rot_loss_z.item(),
                "grip_loss": grip_loss.item(),
                "collision_loss": collision_loss.item(),
                "lr": self._optimizer.param_groups[0]["lr"],
            }
            manage_loss_log(self, loss_log, reset_log=reset_log)
            return_out.update(loss_log)

        # Evaluation metrics logging
        if eval_log:
            with torch.no_grad():
                wpt = torch.cat([x.unsqueeze(0) for x in wpt])  # Reconstruct waypoints

                # Get predicted actions
                pred_wpt, pred_rot_quat, _, _ = self.get_pred(
                    out,
                    rot_q,
                    grip_q,
                    collision_q,
                    y_q,
                    rev_trans,
                    dyn_cam_info=dyn_cam_info,
                )

                # Compute and log evaluation metrics
                return_log = manage_eval_log(
                    self=self,
                    tasks=tasks,
                    wpt=wpt,
                    pred_wpt=pred_wpt,
                    action_rot=action_rot,
                    pred_rot_quat=pred_rot_quat,
                    action_grip_one_hot=action_grip_one_hot,
                    grip_q=grip_q,
                    action_collision_one_hot=action_collision_one_hot,
                    collision_q=collision_q,
                    reset_log=reset_log,
                )

                return_out.update(return_log)

        return return_out

    @torch.no_grad()
    def act(
            self, 
            observation: dict, 
        ) -> ActResult:
        """Generate action based on current observation.
        
        Args:
            observation: Dictionary containing environment observations:
                - lang_goal_tokens: Language instruction embeddings (optional)
                - low_dim_state: Proprioceptive state (joint positions, etc.)
                - camera feeds: Visual inputs
            
        Returns:
            ActResult: Contains continuous action values
        """
        # Language Goal Processing
        if self.add_lang:
            # Extract and encode language tokens using CLIP model
            lang_goal_tokens = observation.get("lang_goal_tokens", None).long()
            _, lang_goal_embs = _clip_encode_text(self.clip_model, lang_goal_tokens[0])
            lang_goal_embs = lang_goal_embs.float()
        else:
            # Create dummy language embeddings if not used
            lang_goal_embs = (
                torch.zeros(observation["lang_goal_embs"].shape)
                .float()
                .to(self._device)
            )
        # observation.keys(): 'ignore_collisions', 'low_dim_state', 'lang_goal_tokens'
        # Proprioceptive Data Processing
        proprio = arm_utils.stack_on_channel(observation["low_dim_state"])

        # Preprocess raw camera observations into usable formats
        obs, pcd = peract_utils._preprocess_inputs(observation, self.cameras)

        # Extract point cloud and image features
        pc, img_feat = rvt_utils.get_pc_img_feat(obs, pcd)
        # Constrain point cloud to scene boundaries
        pc, img_feat = rvt_utils.move_pc_in_bound(
            pc, img_feat, self.scene_bounds, no_op=not self.move_pc_in_bound
        )

        # Point Cloud Normalization
        # TODO: Vectorize
        pc_new = []
        rev_trans = []
        for _pc in pc:
            a, b = place_pc_in_cube(
                _pc,
                with_mean_or_bounds=self._place_with_mean,
                scene_bounds=None if self._place_with_mean else self.scene_bounds,
            )
            pc_new.append(a)
            rev_trans.append(b)
        pc = pc_new
        # print(pc[0].shape)
        # pcd_visualize(pc[0], img_feat[0])

        # Network Input Preparation
        bs = len(pc)  # Batch size (typically 1 during inference)
        nc = self._net_mod.num_img  # Number of camera views
        h = w = self._net_mod.img_size  # Image dimensions
        dyn_cam_info = None  # Placeholder for dynamic camera adjustments

        # Neural Network Forward Pass
        out = self._network(
            pc=pc,
            img_feat=img_feat,
            proprio=proprio,
            lang_emb=lang_goal_embs,
            img_aug=0,  # no img augmentation while acting
        )

        # Extract Q-values for different action components
        _, rot_q, grip_q, collision_q, y_q, _ = self.get_q(
            out, 
            dims=(bs, nc, h, w),
            only_pred=True,      # Return predictions only
            get_q_trans=False    # Skip translation Q-values
        )
    
        # Convert Q-values to executable actions
        pred_wpt, pred_rot_quat, pred_grip, pred_coll = self.get_pred(
            out, 
            rot_q, 
            grip_q, 
            collision_q, 
            y_q, 
            rev_trans,           # Inverse transformations for denormalization
            dyn_cam_info
        )
        
        # Combine action components into continuous control vector
        continuous_action = np.concatenate(
            (
                pred_wpt[0].cpu().numpy(),    # Waypoint coordinates (x,y,z)
                pred_rot_quat[0],             # Rotation quaternion (x,y,z,w)
                pred_grip[0].cpu().numpy(),   # Gripper open/close state
                pred_coll[0].cpu().numpy(),   # Collision avoidance flag
            )
        )

        return ActResult(continuous_action)


    def get_q(self, out, dims, only_pred=False, get_q_trans=True):
        # Unpack dimensions
        batch_size, num_cameras, height, width = dims
        assert isinstance(only_pred, bool), "only_pred must be boolean type"

        # Initialize placeholder for point cloud data
        points = None

        # ====================== Translation Q-values ======================
        if get_q_trans:
            # Reshape translation features: [BS, NC, H, W] -> [BS, H*W, NC]
            trans_q = out["trans"].view(batch_size, num_cameras, height * width).transpose(1, 2)
            
            # Avoid modifying original tensor during training
            if not only_pred:
                trans_q = trans_q.clone()

            # Handle two-stage architecture
            if self.stage_two:
                # Extract second stage features
                out = out["mvt2"]
                # Reshape second stage translation features
                trans_q_stage2 = out["trans"].view(
                    batch_size, num_cameras, height * width
                ).transpose(1, 2)
                
                if not only_pred:
                    trans_q_stage2 = trans_q_stage2.clone()
                
                # Concatenate features from both stages
                trans_q = torch.cat((trans_q, trans_q_stage2), dim=2)
        else:
            trans_q = None
            if self.stage_two:
                out = out["mvt2"]  # Use second stage output directly


        # ===================== Action Component Q-values ==================
        # Rotation Q-values handling based on version
        if self.rot_ver == 1:
            # Enhanced rotation handling with axis-specific features
            rot_q = torch.cat((out["feat_x"], out["feat_y"], out["feat_z"]),
                                dim=-1).view(batch_size, -1)  # Concatenate axis features [BS, 3*num_rot_classes]
            
            # Extract gripper and collision from remaining features
            ex_rot_features = out["feat_ex_rot"].view(batch_size, -1)
            grip_q = ex_rot_features[:, :2]    # [BS, 2]
            collision_q = ex_rot_features[:, 2:]  # [BS, 2]
            
        else:
            raise ValueError(f"Invalid rotation version: {self.rot_ver}")

        # Placeholder for future extension
        y_q = None

        return trans_q, rot_q, grip_q, collision_q, y_q, points
    

    def get_pred(
        self,
        out,
        rot_q,
        grip_q,
        collision_q,
        y_q,
        rev_trans,
        dyn_cam_info,
    ):
        if self.stage_two:
            assert y_q is None
            mvt1_or_mvt2 = False
        else:
            mvt1_or_mvt2 = True

            
        # Get predicted waypoints in local coordinates
        pred_wpt_local = self._net_mod.get_wpt(
            out, mvt1_or_mvt2, dyn_cam_info,
        )

        # Convert local waypoints to world coordinates using reverse transformations
        pred_wpt = []
        for _pred_wpt_local, _rev_trans in zip(pred_wpt_local, rev_trans):
            pred_wpt.append(_rev_trans(_pred_wpt_local))
        pred_wpt = torch.cat([x.unsqueeze(0) for x in pred_wpt])

        # Decode rotation predictions from logits
        pred_rot = torch.cat(
            (
                rot_q[:,
                    0 * self._num_rotation_classes : 1 * self._num_rotation_classes,
                ].argmax(1, keepdim=True),
                rot_q[:,
                    1 * self._num_rotation_classes : 2 * self._num_rotation_classes,
                ].argmax(1, keepdim=True),
                rot_q[:,
                    2 * self._num_rotation_classes : 3 * self._num_rotation_classes,
                ].argmax(1, keepdim=True),
            ), dim=-1,
        )
        pred_rot_quat = aug_utils.discrete_euler_to_quaternion(
            pred_rot.cpu(), self._rotation_resolution
        )
        pred_grip = grip_q.argmax(1, keepdim=True)
        pred_coll = collision_q.argmax(1, keepdim=True)

        return pred_wpt, pred_rot_quat, pred_grip, pred_coll


    @torch.no_grad()
    def get_action_trans(
        self,
        waypoint_local: torch.Tensor,
        point_cloud: torch.Tensor,
        out: dict,
        camera_info: dict,
        dims: tuple,
    ) -> torch.Tensor:
        
        batch_size, num_channels, height, width = dims

        # Stage 1: Project waypoints to image coordinates
        img_coords_stage1 = self._net_mod.get_pt_loc_on_img(
            waypoint_local.unsqueeze(1),
            mvt1_or_mvt2=True,
            dyn_cam_info=camera_info,
            out=None
        )
        assert img_coords_stage1.shape[1] == 1, "Single coordinate per batch expected"

        # Stage 2 processing (when using two-stage architecture)
        if self.stage_two:
            # Project waypoints using second stage features
            img_coords_stage2 = self._net_mod.get_pt_loc_on_img(
                waypoint_local.unsqueeze(1),
                mvt1_or_mvt2=False,
                dyn_cam_info=camera_info,
                out=out,
            )
            assert img_coords_stage2.shape[1] == 1

            # Combine stage1 and stage2 coordinates
            img_coords = torch.cat((img_coords_stage1, img_coords_stage2), dim=-2)
            num_channels *= 2  # Double channels for combined features
        else:
            img_coords = img_coords_stage1

        # Reshape coordinates: [BS, 1, Num_Views, 2] => [BS, Num_Views, 2]
        img_coords = img_coords.squeeze(1)
        # print('coords: ', img_coords[0, :, :])
        # Generate heatmaps for all views and batches
        heatmap_flat = generate_hm_from_pt(
            img_coords.reshape(-1, 2),  # Flatten to [BS*Num_Views, 2]
            (height, width),
            sigma=self.gt_hm_sigma,            # Gaussian kernel stddev
            thres_sigma_times=3                # Truncate kernel at 3σ
        )
        # print('heatmap: ', heatmap_flat.shape)

        

        # Reshape to final action translation format
        action_heatmap = heatmap_flat.view(batch_size, num_channels, height * width)
        
        return action_heatmap.transpose(1, 2).clone()  # [BS, H*W, C]
    

    @torch.no_grad()
    def get_mixup_action_trans(
        self,
        waypoint_local: torch.Tensor,
        ori_waypoint_local: torch.Tensor,
        camera_info: dict,
        dims: tuple,
        mixup_flag=None,
    ) -> torch.Tensor:
        
        batch_size, num_channels, height, width = dims

        img_coords = self._net_mod.get_pt_loc_on_img(
            waypoint_local.unsqueeze(1),
            mvt1_or_mvt2=True,
            dyn_cam_info=camera_info,
            out=None
        )

        ori_img_coords = self._net_mod.get_pt_loc_on_img(
            ori_waypoint_local.unsqueeze(1),
            mvt1_or_mvt2=True,
            dyn_cam_info=camera_info,
            out=None
        )
        assert ori_img_coords.shape[1] == 1, "Single coordinate per batch expected"

        # Reshape coordinates: [BS, 1, Num_Views, 2] => [BS, Num_Views, 2]
        img_coords = img_coords.squeeze(1)
        ori_img_coords = ori_img_coords.squeeze(1)
        # print('coords: ', img_coords[0, :, :])
        # Generate heatmaps for all views and batches
        heatmap_flat = generate_hm_from_pt(
            img_coords.reshape(-1, 2),  # Flatten to [BS*Num_Views, 2]
            (height, width),
            sigma=self.gt_hm_sigma,            # Gaussian kernel stddev
            thres_sigma_times=3,                # Truncate kernel at 3σ
        )
        ori_heatmap_flat = generate_hm_from_pt(
            ori_img_coords.reshape(-1, 2),  # Flatten to [BS*Num_Views, 2]
            (height, width),
            sigma=self.gt_hm_sigma,            # Gaussian kernel stddev
            thres_sigma_times=3,                # Truncate kernel at 3σ
        )
        mixup_heatmap_flat = heatmap_flat + ori_heatmap_flat

        # Reshape to final action translation format
        mixup_action_heatmap = mixup_heatmap_flat.view(batch_size, num_channels, height * width)
        
        return mixup_action_heatmap.transpose(1, 2).clone()  # [BS, H*W, C]
    

    def reset(self):
        pass

    def eval(self):
        self._network.eval()

    def train(self):
        self._network.train()
