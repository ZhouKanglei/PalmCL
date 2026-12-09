import os
import random
import struct

import numpy as np
import torch
from torch.utils.data import Dataset

from dataloader.loader import loader as BaseLoader


SUBJECTS = tuple("P{}".format(index) for index in range(9))
GESTURES = ("1", "2", "3", "4", "5", "6", "7", "8", "9",
            "I", "IP", "L", "MP", "RP", "T", "TIP", "Y")
SUBJECT_CUBES = {
    "P0": 200, "P1": 200, "P2": 200, "P3": 180, "P4": 180,
    "P5": 180, "P6": 170, "P7": 160, "P8": 150,
}


def read_msra_depth(path):
    with open(path, "rb") as depth_file:
        width, height, left, top, right, bottom = struct.unpack(
            "6I", depth_file.read(24)
        )
        crop = np.fromfile(depth_file, dtype=np.float32)
    expected = (right - left) * (bottom - top)
    if crop.size != expected:
        raise ValueError("Invalid MSRA depth payload: {}".format(path))
    depth = np.zeros((height, width), dtype=np.float32)
    depth[top:bottom, left:right] = crop.reshape(bottom - top, right - left)
    return depth


class PairedMSRACropDataset(BaseLoader, Dataset):
    """Paired randomly cropped student and complete teacher MSRA streams."""

    def __init__(
        self, root_dir, phase, test_subject=0, img_size=128,
        crop_min=0.15, crop_max=0.45, aug_para=(10, 0.2, 180),
        random_crop=True,
    ):
        BaseLoader.__init__(self, root_dir, phase, img_size, "joint_mean", "msra")
        self.paras = (241.42, 241.42, 160.0, 120.0)
        self.flip = -1
        self.allJoints = True
        self.joint_num = 21
        self.crop_min = crop_min
        self.crop_max = crop_max
        self.random_crop = random_crop
        self.aug_para = aug_para
        self.aug_modes = ["rot", "com", "sc"]
        self.samples = []

        selected = [SUBJECTS[test_subject]] if phase == "test" else [
            subject for subject in SUBJECTS if subject != SUBJECTS[test_subject]
        ]
        for subject in selected:
            for gesture in GESTURES:
                gesture_dir = os.path.join(root_dir, subject, gesture)
                joint_path = os.path.join(gesture_dir, "joint.txt")
                if not os.path.isfile(joint_path):
                    continue
                joints = np.loadtxt(joint_path, skiprows=1, dtype=np.float32).reshape(-1, 21, 3)
                joints[:, :, 2] *= -1
                for frame_index, joint in enumerate(joints):
                    depth_path = os.path.join(
                        gesture_dir, "{:06d}_depth.bin".format(frame_index)
                    )
                    if os.path.isfile(depth_path):
                        self.samples.append((depth_path, joint, subject))
        if not self.samples:
            raise RuntimeError("No MSRA samples found under {}".format(root_dir))

    def __len__(self):
        return len(self.samples)

    def _sample_points(self, image, center, cube, transform):
        cloud = self.getpcl(image, center, cube, transform, self.paras)
        if cloud.shape[0] == 0:
            return np.zeros((self.sample_num, 3), dtype=np.float32)
        indices = np.arange(cloud.shape[0])
        replace = cloud.shape[0] < self.sample_num
        selected = np.random.choice(indices, self.sample_num, replace=replace)
        return cloud[selected].astype(np.float32)

    def _random_edge_crop(self, image, index):
        if not self.random_crop:
            return image.copy()
        if self.phase == "test":
            rng = random.Random(index)
            edge = rng.randrange(4)
            ratio = rng.uniform(self.crop_min, self.crop_max)
        else:
            edge = random.randrange(4)
            ratio = random.uniform(self.crop_min, self.crop_max)
        cropped = image.copy()
        pixels = max(1, int(round(self.img_size * ratio)))
        if edge == 0:
            cropped[:pixels, :] = 1.0
        elif edge == 1:
            cropped[-pixels:, :] = 1.0
        elif edge == 2:
            cropped[:, :pixels] = 1.0
        else:
            cropped[:, -pixels:] = 1.0
        return cropped

    def __getitem__(self, index):
        depth_path, joint_xyz, subject = self.samples[index]
        depth = read_msra_depth(depth_path)
        center_xyz = joint_xyz.mean(axis=0)
        center_uvd = self.joint3DToImg(center_xyz)
        cube_size = np.full(3, SUBJECT_CUBES[subject], dtype=np.float32)
        label_crop = joint_xyz - center_xyz.reshape(1, 3)
        depth_crop, transform = self.Crop_Image_deep_pp(
            depth, center_uvd, cube_size, (self.img_size, self.img_size), self.paras
        )

        if self.phase == "train":
            mode, offset, rotation, scale = self.rand_augment(
                sigma_com=self.aug_para[0], sigma_sc=self.aug_para[1],
                rot_range=self.aug_para[2]
            )
            complete, _, label_crop, cube, center_uvd, transform, _ = self.augmentCrop(
                depth_crop, label_crop, center_uvd, cube_size, transform,
                mode, offset, rotation, scale, self.paras
            )
            label = label_crop / (cube[2] / 2.0)
        else:
            complete = self.normalize_img(
                depth_crop.max(), depth_crop, center_xyz, cube_size
            )
            cube = cube_size
            label = label_crop / (cube[2] / 2.0)

        center = self.jointImgTo3D(center_uvd)
        incomplete = self._random_edge_crop(complete, index)

        rng_state = np.random.get_state()
        student_points = self._sample_points(incomplete, center, cube, transform)
        np.random.set_state(rng_state)
        teacher_points = self._sample_points(complete, center, cube, transform)

        image = torch.from_numpy(incomplete).float().unsqueeze(0)
        complete_image = torch.from_numpy(complete.copy()).float().unsqueeze(0)
        student_points = torch.from_numpy(student_points).float()
        teacher_points = torch.from_numpy(teacher_points).float()
        label = torch.from_numpy(label.astype(np.float32))
        center = torch.from_numpy(center.astype(np.float32))
        transform = torch.from_numpy(np.asarray(transform, dtype=np.float32))
        cube = torch.from_numpy(np.asarray(cube, dtype=np.float32))
        camera = torch.tensor(self.paras, dtype=torch.float32)
        volume = torch.tensor(float(cube[2]), dtype=torch.float32)
        return (
            image, student_points, label, center, transform, cube, camera, volume,
            complete_image, teacher_points, center.clone(), transform.clone(), cube.clone(),
        )
