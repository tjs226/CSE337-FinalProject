import pybullet as p
import pybullet_data
import gym
from gym import spaces
import numpy as np
import os

class SimpleTruckEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}



    # Overriden Gym Function 
    def __init__(self, track_length=20.0, render_mode="human"):
        super().__init__() #call the Gym Constructor 
        self.track_length = track_length
        self.render_mode = render_mode

        self.physics_client = p.connect(p.GUI if render_mode == "human" else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)
        self.time_step = 1 / 240
        p.setTimeStep(self.time_step)

        # Truck parameters
        self.torque = 95
        self.velocities = [6, 12, 16]  # slow, medium, fast
        self.action_space = spaces.Discrete(len(self.velocities))
        self.truck_mass = 2.5
        self.linear_damping = 0.05
        self.angular_damping = 0.23  # BIG EFFECT ON WHEEL LIFT

        # Load plane
        self.plane = p.loadURDF("plane.urdf")

        # Truck URDF
        self.truck_start_pos = [0, 0, 0.25]
        self.truck_urdf = os.path.join(os.getcwd(), "truck_env", "simple_truck.urdf")
        self.truck = None
        self.rear_wheels = []
        self.front_wheels = [0, 1]  # front wheel link indices

        self.reset_truck()

        # Obstacle in middle
        self.obstacle_pos = [self.track_length / 2.6, 0, 0.1]
        self.obstacle_size = [0.3, 15, 0.2]
        self.obstacle = None

        # Start & finish lines
        self.start_line = 0.0
        self.finish_line = self.track_length
        self.start_line_id = None
        self.finish_line_id = None

        # Observation space
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)

        self.steps = 0
        self.obstacle_cleared = False
        self.prev_pos = self.truck_start_pos[0]

        # Draw obstacle and lines
        self._draw_obstacle()
        self._draw_lines()





    def reset_truck(self):
        if self.truck:
            p.resetBasePositionAndOrientation(self.truck, self.truck_start_pos, [0, 0, 0, 1])
        else:
            self.truck = p.loadURDF(self.truck_urdf, self.truck_start_pos)
            self.rear_wheels = [2, 3]  # rear wheels powered
        p.changeDynamics(self.truck, -1, mass=self.truck_mass,
                         linearDamping=self.linear_damping,
                         angularDamping=self.angular_damping)

    def _draw_obstacle(self):
        col_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[s/2 for s in self.obstacle_size])
        vis_shape = p.createVisualShape(p.GEOM_BOX, halfExtents=[s/2 for s in self.obstacle_size], rgbaColor=[1, 0, 0, 1])
        self.obstacle = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_shape,
                                          baseVisualShapeIndex=vis_shape, basePosition=self.obstacle_pos)

    def _draw_lines(self):
        track_width = 15.0
        line_height = 0.01
        line_length = 0.2

        # Start line
        col_start = p.createCollisionShape(p.GEOM_BOX, halfExtents=[line_length/2, track_width/2, line_height/2])
        vis_start = p.createVisualShape(p.GEOM_BOX, halfExtents=[line_length/2, track_width/2, line_height/2], rgbaColor=[0, 1, 0, 1])
        self.start_line_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_start,
                                               baseVisualShapeIndex=vis_start, basePosition=[self.start_line, 0, line_height/2])

        # Finish line
        col_finish = p.createCollisionShape(p.GEOM_BOX, halfExtents=[line_length/2, track_width/2, line_height/2])
        vis_finish = p.createVisualShape(p.GEOM_BOX, halfExtents=[line_length/2, track_width/2, line_height/2], rgbaColor=[0, 1, 0, 1])
        self.finish_line_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_finish,
                                                baseVisualShapeIndex=vis_finish, basePosition=[self.finish_line, 0, line_height/2])



    # Overridden Gym Function
    def reset(self, seed=None, options=None):
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)
        self.plane = p.loadURDF("plane.urdf")
        self.truck = p.loadURDF(self.truck_urdf, self.truck_start_pos)
        self.rear_wheels = [2, 3]
        self._draw_obstacle()
        self._draw_lines()
        self.steps = 0
        self.obstacle_cleared = False
        self.prev_pos = self.truck_start_pos[0]
        self.reset_truck()

        for _ in range(50):
            p.stepSimulation()

        # Camera showing full track
        track_midpoint = self.track_length / 2
        camera_distance = max(self.track_length, 20)
        p.resetDebugVisualizerCamera(cameraDistance=camera_distance,
                                     cameraYaw=0,
                                     cameraPitch=-60,
                                     cameraTargetPosition=[track_midpoint, 0, 0])

        return self._get_obs(), {}



    # Overridden Gym Function
    def step(self, action):
        action = max(0, min(len(self.velocities)-1, action))
        velocity = self.velocities[action]

        torque = self.torque
        if action == 2:  # fast speed
            torque *= 1.2  # helps lift front wheels

        for wheel in self.rear_wheels:
            p.setJointMotorControl2(self.truck, wheel, p.VELOCITY_CONTROL,
                                    targetVelocity=velocity, force=torque)

        p.stepSimulation()
        self.steps += 1

        obs = self._get_obs() #state vector 
        pos = obs[0]
        pitch, roll = obs[3], obs[4]
        ang_vel = obs[5]

        delta_x = pos - self.prev_pos
        self.prev_pos = pos

        reward = 0
        reward += 1 * delta_x if delta_x > 0 else -1 # General Step Penality
        done = False

        # Penalize flipping
        if abs(pitch) > 1.5 or abs(roll) > 1.5:
            reward -= 50
            done = True

        # Slipping penalty
        if abs(ang_vel) > 5.0:
            reward -= 5

        # Obstacle clearance bonus
        front_wheel_pos = p.getLinkState(self.truck, self.front_wheels[0])[0]
        if front_wheel_pos[2] > self.obstacle_size[2] + 0.05 and pos > self.obstacle_pos[0]:
            if not self.obstacle_cleared:
                reward += 200
                self.obstacle_cleared = True

        # Penalize only if front wheels touch front face of obstacle
        stuck = False
        for wheel in self.front_wheels:
            cps = p.getContactPoints(bodyA=self.truck, bodyB=self.obstacle, linkIndexA=wheel)
            if cps:
                for cp in cps:
                    contact_x = cp[5][0]  # world x of contact
                    obstacle_front = self.obstacle_pos[0] - self.obstacle_size[0]/2
                    if contact_x <= obstacle_front + 0.02: # 0.02 margin of error 
                        stuck = True
                        break
            if stuck:
                break

        if stuck and not self.obstacle_cleared:
            reward -= 10
            done = True # end simulation if stuck

        # Finish line
        if pos >= self.finish_line:
            if self.obstacle_cleared:
                reward += 300
            done = True # end simulation of finish line crossed

        return obs, reward, done, False, {}



    def _get_obs(self):
        pos, orientation = p.getBasePositionAndOrientation(self.truck)
        vel, ang_vel = p.getBaseVelocity(self.truck)
        pitch, roll, _ = p.getEulerFromQuaternion(orientation)
        return np.array([pos[0], pos[2], vel[0], pitch, roll, ang_vel[0]], dtype=np.float32)


    # Overridden Gym Function
    def render(self):
        if self.render_mode == "human":
            p.stepSimulation()


    # Overridden Gym Function
    def close(self):
        p.disconnect()
