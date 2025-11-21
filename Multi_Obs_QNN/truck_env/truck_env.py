import pybullet as p
import pybullet_data
import gym
from gym import spaces
import numpy as np
import os

class SimpleTruckEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, track_length=30.0, render_mode=None):
        super().__init__()
        self.track_length = track_length
        self.render_mode = render_mode

        self.physics_client = p.connect(p.GUI if render_mode == "human" else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)
        self.time_step = 1 / 240
        p.setTimeStep(self.time_step)

        # Truck parameters - Balanced for stability with wheelie capability on action 2
        self.torque = 200  # Base torque for slow/medium speeds
        self.velocities = [4, 6, 8]  # slow, medium, fast
        self.action_space = spaces.Discrete(len(self.velocities))
        self.truck_mass = 2.3  # Slightly lighter but not too light
        self.linear_damping = 0.04  # Moderate resistance
        self.angular_damping = 0.20  # More stability (was 0.15)

        # Load plane with friction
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
        self.obstacles = []
        self.obstacle_configs = [                            # depth,    ,height.      RANKINGS:
            {'pos': [self.track_length / 4.5, 0, 0.1], 'size': [0.35, 30, 0.35]},    # First obstacle  (1 tall, 2 Thick)
            {'pos': [self.track_length / 2.2, 0, 0.15],'size': [0.40, 30, 0.25]},    # Second obstacle (3 tall, 1 Thick)
            # Possible Thickeness = [0.30, 0.35, 0.40]
            # Possible Hieghts = [0.25, 0.30, 0.35]

            #Note: There is also varrying distances between the obstacles 
        ]
        self.obstacles_cleared = [False, False]  # Now tracking 2 obstacles

        # Start & finish lines
        self.start_line = 0.0
        self.finish_line = self.track_length
        self.start_line_id = None
        self.finish_line_id = None

        # Observation space: [x_pos, z_pos, x_vel, pitch, roll, ang_vel]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)

        self.steps = 0
        self.prev_pos = self.truck_start_pos[0]

        # Draw obstacles and lines
        self._draw_obstacles()
        self._draw_lines()

    def reset_truck(self):
        if self.truck:
            p.resetBasePositionAndOrientation(self.truck, self.truck_start_pos, [0, 0, 0, 1])
        else:
            self.truck = p.loadURDF(self.truck_urdf, self.truck_start_pos)
            self.rear_wheels = [2, 3]
        
        # Apply heavier mass and more damping for stability
        p.changeDynamics(self.truck, -1, mass=self.truck_mass,
                         linearDamping=self.linear_damping,
                         angularDamping=self.angular_damping)
        
        # Increase friction on rear wheels for better grip
        for wheel in self.rear_wheels:
            p.changeDynamics(self.truck, wheel, 
                           lateralFriction=2.5,  # More grip
                           spinningFriction=0.01,
                           rollingFriction=0.01)
        
        # Moderate friction on front wheels
        for wheel in self.front_wheels:
            p.changeDynamics(self.truck, wheel,
                           lateralFriction=1.2,  # More stable than before
                           spinningFriction=0.005,
                           rollingFriction=0.005)

    def _draw_obstacles(self):
        for config in self.obstacle_configs:
            col_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[s/2 for s in config['size']])
            vis_shape = p.createVisualShape(p.GEOM_BOX, halfExtents=[s/2 for s in config['size']], 
                                           rgbaColor=[1, 0, 0, 1])
            obstacle = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_shape,
                                        baseVisualShapeIndex=vis_shape, basePosition=config['pos'])
            self.obstacles.append(obstacle)

    def _draw_lines(self):
        track_width = 30.0
        line_height = 0.01
        line_length = 0.2

        # Start line
        col_start = p.createCollisionShape(p.GEOM_BOX, halfExtents=[line_length/2, track_width/2, line_height/2])
        vis_start = p.createVisualShape(p.GEOM_BOX, halfExtents=[line_length/2, track_width/2, line_height/2], 
                                       rgbaColor=[0, 1, 0, 1])
        self.start_line_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_start,
                                               baseVisualShapeIndex=vis_start, 
                                               basePosition=[self.start_line, 0, line_height/2])

        # Finish line
        col_finish = p.createCollisionShape(p.GEOM_BOX, halfExtents=[line_length/2, track_width/2, line_height/2])
        vis_finish = p.createVisualShape(p.GEOM_BOX, halfExtents=[line_length/2, track_width/2, line_height/2], 
                                        rgbaColor=[0, 1, 0, 1])
        self.finish_line_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_finish,
                                                baseVisualShapeIndex=vis_finish, 
                                                basePosition=[self.finish_line, 0, line_height/2])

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
        self.obstacles_cleared = [False, False]  # Reset 2 obstacles
        self.prev_pos = self.truck_start_pos[0]
        self.max_distance_reached = 0  # Reset max distance tracking
        self.reset_truck()

        # Let truck settle on ground
        for _ in range(100):
            p.stepSimulation()

        # Camera showing full track
        track_midpoint = self.track_length / 2
        camera_distance = max(self.track_length, 25)
        p.resetDebugVisualizerCamera(cameraDistance=camera_distance,
                                     cameraYaw=0,
                                     cameraPitch=-60,
                                     cameraTargetPosition=[track_midpoint, 0, 0])

        return self._get_obs(), {}

    def step(self, action):
        action = max(0, min(len(self.velocities)-1, action))
        velocity = self.velocities[action]

        # ONLY action 2 (fast) gets massive torque for wheelies
        if action == 2:
            torque = self.torque * 2.0  # 500 torque - enough for wheelie
        elif action == 1:
            torque = self.torque * 1.5  # Medium speed gets slight boost
        else:
            torque = self.torque  # Slow speed uses base torque

        for wheel in self.rear_wheels:
            p.setJointMotorControl2(self.truck, wheel, p.VELOCITY_CONTROL,
                                    targetVelocity=velocity, force=torque)

        p.stepSimulation()
        self.steps += 1

        obs = self._get_obs()
        pos = obs[0]
        pitch, roll = obs[3], obs[4]
        ang_vel = obs[5]

        # Track furthest distance reached
        if not hasattr(self, 'max_distance_reached'):
            self.max_distance_reached = 0
        
        prev_max = self.max_distance_reached
        self.max_distance_reached = max(pos, self.max_distance_reached)
        distance_progress = self.max_distance_reached - prev_max

        reward = 0
        done = False
        
        # PROGRESSIVE DISTANCE REWARDS - More reward the further you go!
        if distance_progress > 0:
            if self.max_distance_reached <= 6.67:  # Before obstacle 1
                reward += 0.5 * distance_progress
            elif self.max_distance_reached <= 13.64:  # Before obstacle 2
                reward += 1.0 * distance_progress
            else:  # After obstacle 2, heading to finish
                reward += 2.0 * distance_progress

        # Penalize flipping
        if abs(pitch) > 1.7 or abs(roll) > 1.5:
            reward -= 50
            done = True

        # Small slipping penalty
        if abs(ang_vel) > 5.0:
            reward -= 0.5

        # Check each obstacle
        front_wheel_pos = p.getLinkState(self.truck, self.front_wheels[0])[0]
        newly_cleared_obstacles = []
        
        for i, (obstacle, config) in enumerate(zip(self.obstacles, self.obstacle_configs)):
            # Obstacle clearance bonus - REDUCED
            if front_wheel_pos[2] > config['size'][2] + 0.05 and pos > config['pos'][0]:
                if not self.obstacles_cleared[i]:
                    reward += 200  # Reduced from 500 so progress matters more
                    self.obstacles_cleared[i] = True
                    newly_cleared_obstacles.append(i + 1)  # 1-indexed for display

            # Check if stuck on obstacle
            stuck = False
            for wheel in self.front_wheels:
                cps = p.getContactPoints(bodyA=self.truck, bodyB=obstacle, linkIndexA=wheel)
                if cps:
                    for cp in cps:
                        contact_x = cp[5][0]
                        obstacle_front = config['pos'][0] - config['size'][0]/2
                        if contact_x <= obstacle_front + 0.02:
                            stuck = True
                            break
                if stuck:
                    break

            if stuck and not self.obstacles_cleared[i]:
                reward -= 50  # Reduced from 100
                done = True

        # Finish line - BONUS
        finished_course = False
        if pos >= self.finish_line:
            if all(self.obstacles_cleared):
                reward += 500  # Reduced from 1000 so progress matters more
                finished_course = True
            else:
                reward -= 50  # Penalty for finishing without clearing obstacles
            done = True

        return obs, reward, done, False, {
            "finished_course": finished_course,
            "newly_cleared_obstacles": newly_cleared_obstacles,
            "total_obstacles_cleared": sum(self.obstacles_cleared)
        }

    def _get_obs(self):
        pos, orientation = p.getBasePositionAndOrientation(self.truck)
        vel, ang_vel = p.getBaseVelocity(self.truck)
        pitch, roll, _ = p.getEulerFromQuaternion(orientation)
        
        # State: [x_pos, z_pos, x_vel, pitch, roll, ang_vel]
        return np.array([
            pos[0], pos[2], vel[0], pitch, roll, ang_vel[0]
        ], dtype=np.float32)

    def render(self):
        if self.render_mode == "human":
            p.stepSimulation()

    def close(self):
        p.disconnect()