import pybullet as p
import pybullet_data
import gym
from gym import spaces
import numpy as np
import os

class SimpleTruckEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, track_length=30.0, render_mode="human"):
        super().__init__()
        self.track_length = track_length
        self.render_mode = render_mode

        self.physics_client = p.connect(p.GUI if render_mode == "human" else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)
        self.time_step = 1 / 240
        p.setTimeStep(self.time_step)

        # Truck parameters
        self.torque = 200
        self.velocities = [4, 6, 8]
        self.action_space = spaces.Discrete(len(self.velocities))
        self.truck_mass = 2.3
        self.linear_damping = 0.04
        self.angular_damping = 0.20

        # Load plane
        self.plane = p.loadURDF("plane.urdf")
        p.changeDynamics(self.plane, -1, lateralFriction=1.5)

        # Truck URDF
        self.truck_start_pos = [0, 0, 0.4]
        self.truck_urdf = os.path.join(os.getcwd(), "truck_env", "simple_truck.urdf")
        self.truck = None
        self.rear_wheels = []
        self.front_wheels = [0, 1]

        self.reset_truck()

        # TWO OBSTACLES
        self.obstacle_configs = [
            {'pos': [self.track_length / 4.5, 0, 0.1], 'size': [0.35, 30, 0.35]},
            {'pos': [self.track_length / 2.2, 0, 0.15], 'size': [0.40, 30, 0.25]},
        ]
        self.obstacles = []
        self.obstacles_cleared = [False, False]

        # Start & finish lines
        self.start_line = 0.0
        self.finish_line = self.track_length
        self.start_line_id = None
        self.finish_line_id = None

        # Observation space: 2 distances now
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(8,),  # was 9 → now 2 distances instead of 3
            dtype=np.float32
        )

        self.steps = 0
        self.prev_pos = self.truck_start_pos[0]

        self._draw_obstacles()
        self._draw_lines()

    def reset_truck(self):
        if self.truck:
            p.resetBasePositionAndOrientation(self.truck, self.truck_start_pos, [0, 0, 0, 1])
        else:
            self.truck = p.loadURDF(self.truck_urdf, self.truck_start_pos)
            self.rear_wheels = [2, 3]
        
        p.changeDynamics(self.truck, -1,
                         mass=self.truck_mass,
                         linearDamping=self.linear_damping,
                         angularDamping=self.angular_damping)
        
        for wheel in self.rear_wheels:
            p.changeDynamics(self.truck, wheel,
                             lateralFriction=2.5,
                             spinningFriction=0.01,
                             rollingFriction=0.01)
        
        for wheel in self.front_wheels:
            p.changeDynamics(self.truck, wheel,
                             lateralFriction=1.2,
                             spinningFriction=0.005,
                             rollingFriction=0.005)

    def _draw_obstacles(self):
        for config in self.obstacle_configs:
            col_shape = p.createCollisionShape(
                p.GEOM_BOX, halfExtents=[s/2 for s in config['size']]
            )
            vis_shape = p.createVisualShape(
                p.GEOM_BOX, halfExtents=[s/2 for s in config['size']],
                rgbaColor=[1, 0, 0, 1]
            )
            obstacle = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col_shape,
                baseVisualShapeIndex=vis_shape,
                basePosition=config['pos']
            )
            self.obstacles.append(obstacle)

    def _draw_lines(self):
        track_width = 30.0
        line_height = 0.01
        line_length = 0.2

        col_start = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[line_length/2, track_width/2, line_height/2]
        )
        vis_start = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[line_length/2, track_width/2, line_height/2],
            rgbaColor=[0, 1, 0, 1]
        )
        self.start_line_id = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=col_start,
            baseVisualShapeIndex=vis_start,
            basePosition=[self.start_line, 0, line_height/2]
        )

        col_finish = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[line_length/2, track_width/2, line_height/2]
        )
        vis_finish = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[line_length/2, track_width/2, line_height/2],
            rgbaColor=[0, 1, 0, 1]
        )
        self.finish_line_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col_finish,
            baseVisualShapeIndex=vis_finish,
            basePosition=[self.finish_line, 0, line_height/2]
        )


    def _detect_obstacles_simple(self):
        """Simple 1D distance to each obstacle."""
        truck_x = p.getBasePositionAndOrientation(self.truck)[0][0]
        dists = []

        for cfg in self.obstacle_configs:
            ox = cfg["pos"][0]
            if ox > truck_x:
                d = ox - truck_x
            else:
                d = 100
            dists.append(d)

        return dists


    def reset(self, seed=None, options=None):
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)

        self.plane = p.loadURDF("plane.urdf")
        p.changeDynamics(self.plane, -1, lateralFriction=1.5)

        self.truck = p.loadURDF(self.truck_urdf, self.truck_start_pos)
        self.rear_wheels = [2, 3]

        self.obstacles = []
        self._draw_obstacles()
        self._draw_lines()

        self.steps = 0
        self.obstacles_cleared = [False, False]
        self.prev_pos = self.truck_start_pos[0]

        self.reset_truck()

        for _ in range(100):
            p.stepSimulation()

        return self._get_obs(), {}


    def step(self, action):
        action = int(np.clip(action, 0, len(self.velocities)-1))
        velocity = self.velocities[action]

        if action == 2:
            torque = self.torque * 2.0
        elif action == 1:
            torque = self.torque * 1.5
        else:
            torque = self.torque

        for wheel in self.rear_wheels:
            p.setJointMotorControl2(
                self.truck, wheel, p.VELOCITY_CONTROL,
                targetVelocity=velocity, force=torque
            )

        p.stepSimulation()
        self.steps += 1

        obs = self._get_obs()
        pos = obs[0]
        pitch, roll = obs[3], obs[4]
        ang_vel = obs[5]

        delta_x = pos - self.prev_pos
        self.prev_pos = pos

        reward = 1 * delta_x if delta_x > 0 else -1
        done = False

        if abs(pitch) > 1.7 or abs(roll) > 1.5:
            reward -= 50
            done = True

        front_z = p.getLinkState(self.truck, self.front_wheels[0])[0][2]
        if front_z > 0.35:
            reward += 2

        if abs(ang_vel) > 5:
            reward -= 5

        front_wheel_pos = p.getLinkState(self.truck, self.front_wheels[0])[0]

        for i, (ob, cfg) in enumerate(zip(self.obstacles, self.obstacle_configs)):
            if (
                front_wheel_pos[2] > cfg['size'][2] + 0.05
                and pos > cfg['pos'][0]
                and not self.obstacles_cleared[i]
            ):
                reward += 500
                self.obstacles_cleared[i] = True

        if pos >= self.finish_line:
            if all(self.obstacles_cleared):
                reward += 1000
            else:
                reward -= 50
            done = True

        return obs, reward, done, False, {}


    def _get_obs(self):
        pos, orn = p.getBasePositionAndOrientation(self.truck)
        vel, ang_vel = p.getBaseVelocity(self.truck)
        pitch, roll, _ = p.getEulerFromQuaternion(orn)

        dist1, dist2 = self._detect_obstacles_simple()

        return np.array([
            pos[0], pos[2], vel[0],
            pitch, roll, ang_vel[0],
            dist1, dist2
        ], dtype=np.float32)

    def render(self):
        if self.render_mode == "human":
            p.stepSimulation()

    def close(self):
        p.disconnect()
