<!--
Copyright 2026, Yutong Wan.
SPDX-License-Identifier: BSD-3-Clause
-->

# Data specification

This document describes the preliminary types and data model used by Phanesim.
Treat it as a design guide rather than the source of truth; the implementation
and JSON schemas may evolve ahead of it.

```python
# We define some basic types like as numpy arrays like this, we dont have a way to enforce the
# shape of the arrays but we can use type hints to indicate the expected shape.
type Scalar = np.float32
type Timestamp = np.int64 # in nanoseconds
type Duration = np.int64 # in nanoseconds
type Path = pathlib.Path
type Vector3 = npt.NDArray[Scalar] # xyz
type Vector4 = npt.NDArray[Scalar] # xyzw
type Quaternion = Vector4 # xyzw
type Matrix4x4 = npt.NDArray[Scalar] # 4x4
type Color = npt.NDArray[Scalar] # rgb
type Timestamps = npt.NDArray[Timestamp] # Nx1
type Positions = npt.NDArray[Vector3] # Nx3
type Quaternions = npt.NDArray[Quaternion] # Nx4

class Transform:
    pos: Vector3
    quat: Quaternion

    @property def mat() -> Matrix4x4: ... # return the 4x4 matrix representation of the transform
    @property def inv() -> Transform: ... # return the inverse transform
    @property def rotmat() -> Matrix3x3: ... # return the 3x3 rotation matrix of the transform
    def __mul__(self, other: Transform) -> Transform: ... # compose two transforms
    def __mul__(self, other: Vector3) -> Vector3: ... # apply the transform to a point

class Vignette:
    # TODO: Define what vignette is, in basalt it's a spline, see:
    #  https://gitlab.freedesktop.org/mateosss/basalt-headers/-/blob/e6db0fb84c69614bc4923fde6c52154c221c1768/include/basalt/calibration/calibration.hpp#L152-158
    path: Path # otherwise maybe just a path to a png like this: https://cvg.cit.tum.de/_detail/data/datasets/visual-inertial-dataset/vingette_0.png?id=data%3Adatasets%3Avisual-inertial-dataset

class CameraModel:
    name: str # e.g. kb4, rt8, pinhole, etc
    parameters: Dict[str, Scalar] # e.g. for kb4: fx, fy, cx, cy, k1, k2, k3, k4

class Camera:
    name: Optional[str] # simple human readable name
    T_b_c: Transform
    intrinsics: CameraModel
    resolution: Tuple[int, int] # w, h
    frequency: Scalar # fps in Hz
    pixel_format: str # e.g. GRAY8, GRAY12, RGB24, YUYV422, etc
    shutter: GLOBAL | ROLLING # Use python's Enum for this
    vignette: Vignette
    exposure: Duration # 0 means none, -1 means auto, otherwise it's the exposure time in nanoseconds
    gain: int # 0 means none, -1 means auto, otherwise it's the gain value in some unit to be defined
    lense_flare: bool # whether to simulate lens flare or not
    chromatic_aberration: bool # whether to simulate chromatic aberration or not
    motion_blur: bool # whether to simulate motion blur or not


class Hand:
    # TODO: The goal of this class will be to parametrize the hand model
    # something like MANO but much simpler and with direct interpretation.
    # We won't use MANO because of its license. For now we'll limit ourselves
    # to simple scaling and texturing parameters.
    name: Optional[str] # simple human readable name
    model: Path # e.g., path to the file with the mesh and rig
    scale_length: Scalar = 1.0
    scale_breadth: Scalar = 1.0
    scale_thickness: Scalar = 1.0
    texture: Optional[Path] = None # path to a texture file, e.g. png
    color_multiply: Optional[Color] # an optional color to multiply the texture by

class CameraMotion: # Camera trajectory
    source: Path # path to a csv file with columns: timestamp, px, py, pz, qx, qy, qz, qw
    ts: Timestamps
    xyz: Positions
    quats: Quaternions

    def __init__(self, source: Path): ...
    def get_pose(timestamp: Timestamp) -> Transform: ... # get the pose of the camera at a given timestamp, use interpolation if needed


class HandMotion:
    # TODO: We need to see how the hand motion is currently parametrized, globally? wrt wrist bone? relative to parent bone?
    source: Path # path to a csv file with hand joints with columns: timestamp, joint1_x, joint1_y, joint1_z, joint1_qx, joint1_qy, joint1_qz, joint1_qw, ..., jointN_x, jointN_y, jointN_z, jointN_qx, jointN_qy, jointN_qz, jointN_qw
    joint_names: List[str] # joint names as appearing on the csv, length J
    ts: Timestamps # Nx1
    joints_xyz: Positions # NxJx3, J is number of joints
    joints_quats: Quaternions # NxJx4

class CameraHandRig:
    # TODO: This models the relationship between the cameras and the hand.
    # Initially let's just "parent" the hands to the head pose.
    # In the future we could add a still simple but better model:
    # - we split yaw rotations in 8.
    # - head translates -> neck translates with lag -> shoulder translates with lag
    # - head rotates -> neck rotates with lag only when current 8-piece changed -> shoulder rotates with lag.
    # - shoulder is already in hand skeleton so the rest of the bone chain follows
    cameras: List[Camera] # C
    hands: List[Hand] # H
    T_c_h: List[List[Transform]] # CxH, T_c_h[c, h] is hand h pose in camera c frame (converts hand joint positions from hand frame to camera frame)

class Sequence:
    name: str # human readable name
    output_path: Path # path to the folder where the dataset will be generated, if in a project, relative to the project output path
    camhand_rig: CameraHandRig
    cam_motions: List[CameraMotion]
    hand_motions: List[HandMotion]

class Project:
    name: str # human readable name
    output_path: Path # path to the folder where the dataset will be generated
    sequences: List[Sequence]
```
