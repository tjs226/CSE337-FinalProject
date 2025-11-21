import os
import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pybullet as p
import pybullet_data

THIS_DIR = os.path.dirname(__file__)

class SimpleTruckEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    DEFAULT_MAX_TORQUE = 30.0
    DEFAULT_MAX_VELOCITY = 300.0

    def __init__(self, render_mode="human", max_torque=DEFAULT_MAX_TORQUE,
                 max_velocity=DEFAULT_MAX_VELOCITY, tile_size=10.0, track_length=50.0):
        super().__init__()
        self.render_mode = render_mode
        self.max_torque = max_torque
        self.max_velocity = max_velocity
        self.tile_size = tile_size
        self.track_length = track_length
        self.done = False

        self.time_step = 1/240
        self.acceleration_per_second = 15.0
        self.current_velocity = 0.0

        if self.render_mode == "human":
            self.client = p.connect(p.GUI)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        else:
            self.client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.time_step)

        self._init_tiles()

        urdf_path = os.path.join(THIS_DIR, "simple_car.urdf")
        self.truck = p.loadURDF(urdf_path, [1.0, 0.0, 0.1])

        self.num_joints = p.getNumJoints(self.truck)
        self.rear_wheels = [self.num_joints - 2, self.num_joints - 1]
        self.front_wheels = [self.num_joints - 4, self.num_joints - 3]

        for j in self.rear_wheels + self.front_wheels:
            p.setJointMotorControl2(self.truck, j, p.VELOCITY_CONTROL, force=0)

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)

    def _init_tiles(self):
        self.tile_ids = []
        plane_path = os.path.join(pybullet_data.getDataPath(), "plane.urdf")
        num_tiles = int(self.track_length / self.tile_size) + 1
        for i in range(num_tiles):
            tid = p.loadURDF(plane_path, [i*self.tile_size, 0, 0])
            self.tile_ids.append((tid, i))

    
    def reset(self, seed=None, options=None):
        p.resetBasePositionAndOrientation(self.truck, [1.0, 0.0, 0.1], [0,0,0,1])
        p.resetBaseVelocity(self.truck, [0,0,0], [0,0,0])
        for j in self.rear_wheels + self.front_wheels:
            p.resetJointState(self.truck, j, 0, 0)
            p.setJointMotorControl2(self.truck, j, p.VELOCITY_CONTROL, force=0)
        self.done = False
        self.current_velocity = 0.0
        return self._get_obs(), {}

    def step(self, action):
        # Stop input if flipped
        if self.done:
            self.current_velocity = 0.0
            for j in self.rear_wheels + self.front_wheels:
                p.setJointMotorControl2(self.truck, j, p.VELOCITY_CONTROL, targetVelocity=0, force=0)
            p.stepSimulation()
            self._enforce_2d_constraints()
            self._follow_camera_side_view()
            obs = self._get_obs()
            return obs, 0.0, True, False, {}

        torque_map = {0: 0.0, 1: self.max_torque, 2: -self.max_torque}
        rear_torque = torque_map.get(action, 0.0)

        acceleration = (rear_torque / self.max_torque) * self.acceleration_per_second * self.time_step
        self.current_velocity += acceleration
        self.current_velocity = np.clip(self.current_velocity, -self.max_velocity, self.max_velocity)

        for j in self.rear_wheels:
            p.setJointMotorControl2(self.truck, j, p.VELOCITY_CONTROL, targetVelocity=self.current_velocity, force=50)
        for j in self.front_wheels:
            p.setJointMotorControl2(self.truck, j, p.VELOCITY_CONTROL, targetVelocity=self.current_velocity*0.5, force=10)

        p.stepSimulation()
        self._enforce_2d_constraints()
        self._follow_camera_side_view()

        obs = self._get_obs()
        return obs, 0.0, self.done, False, {}

    def _get_obs(self):
        pos, ori = p.getBasePositionAndOrientation(self.truck)
        lin_vel, ang_vel = p.getBaseVelocity(self.truck)
        euler = p.getEulerFromQuaternion(ori)
        return np.array([pos[0], pos[1], pos[2], euler[1], lin_vel[0], lin_vel[1]], dtype=np.float32)

    def _enforce_2d_constraints(self):
        pos, ori = p.getBasePositionAndOrientation(self.truck)
        lin_vel, ang_vel = p.getBaseVelocity(self.truck)

        # convert to lists for modification
        lin_vel = list(lin_vel)
        ang_vel = list(ang_vel)

        new_pos = [pos[0], 0, pos[2]]
        lin_vel[1] = 0
        ang_vel[0] = 0
        ang_vel[2] = 0

        roll, pitch, yaw = p.getEulerFromQuaternion(ori)
        locked_quat = p.getQuaternionFromEuler([0.0, pitch, 0.0])
        p.resetBasePositionAndOrientation(self.truck, new_pos, locked_quat)
        p.resetBaseVelocity(self.truck, lin_vel, ang_vel)

        # Immediate flip at 90 degrees
        if abs(pitch) >= np.pi/2:
            self.done = True
            self.current_velocity = 0.0
            for j in self.rear_wheels + self.front_wheels:
                p.setJointMotorControl2(self.truck, j, p.VELOCITY_CONTROL, targetVelocity=0, force=0)

    def _follow_camera_side_view(self):
        pos, _ = p.getBasePositionAndOrientation(self.truck)
        p.resetDebugVisualizerCamera(
            cameraDistance=7.0,
            cameraYaw=0,
            cameraPitch=-10,
            cameraTargetPosition=[pos[0], pos[1]+2.5, pos[2]+0.5]
        )

    def render(self, mode="human"):
        pass

    def close(self):
        try:
            p.disconnect()
        except Exception:
            pass
