import numpy as np
import matplotlib.pyplot as plt
from truck_env.truck_env import SimpleTruckEnv

# MPC Parameters
H = 18  # Planning horizon (number of steps to look ahead) (worked well at 25)
N_SEQ = 100  # Number of random action sequences to sample
MAX_EPISODES = 5  # Number of episodes to test
MAX_STEPS_PER_EPISODE = 3500

ACTION_SIZE = 3  # 3 speeds: slow (0), medium (1), fast (2)


class MPPIController:
    """
    Model Predictive Path Integral Controller (Simplified Version)
    Maintains a persistent mean action sequence and samples around it.
    """
    def __init__(self, H=30, N_seq=100, sigma=0.5):
        """
        Args:
            H: Planning horizon
            N_seq: Number of action sequences to sample
            sigma: Standard deviation for Gaussian noise sampling
        """
        self.H = H
        self.N_seq = N_seq
        self.sigma = sigma
        
        # Persistent mean sequence - starts as all medium speed (action 1)
        self.U_mean = np.ones(H, dtype=int)  # Initialize to medium speed
        
    def action(self, state, env, plot=False, plot_best=5):
        """
        Select action using MPPI algorithm.
        
        Args:
            state: Current state
            env: Environment instance
            plot: Whether to plot trajectories
            plot_best: Number of best trajectories to plot
            
        Returns:
            best_action: Action to take
            best_cost: Cost of best trajectory
        """
        H, N_seq, sigma = self.H, self.N_seq, self.sigma
        
        # 0. Shift previous mean sequence (warm start - reuse previous solution)
        self.U_mean[:-1] = self.U_mean[1:]
        self.U_mean[-1] = 1  # Default to medium speed for new last action
        
        # 1. Sample action sequences with Gaussian noise around mean
        # For discrete actions, we'll sample continuous then round/clip
        U_samples = np.zeros((N_seq, H), dtype=int)
        for i in range(N_seq):
            # Add Gaussian noise and clip to valid action range
            noisy_actions = self.U_mean + sigma * np.random.randn(H)
            U_samples[i] = np.clip(np.round(noisy_actions), 0, ACTION_SIZE-1).astype(int)
        
        # 2. Roll out all trajectories and compute costs
        all_trajectories = []
        costs = np.zeros(N_seq)
        
        for i in range(N_seq):
            trajectory, total_cost = roll_out_trajectory(state, U_samples[i], env)
            all_trajectories.append(trajectory)
            costs[i] = total_cost
        
        # 3. Select the best trajectory (lowest cost) - Simplified MPPI
        best_idx = np.argmin(costs)
        best_sequence = U_samples[best_idx]
        
        # Update mean for next iteration
        self.U_mean = best_sequence.copy()
        
        # Optional plotting
        if plot:
            best_indices = np.argsort(costs)[:plot_best]
            plt.figure(figsize=(12, 5))
            
            # Plot 1: Position over time
            plt.subplot(1, 2, 1)
            for idx in best_indices:
                traj = all_trajectories[idx]
                plt.plot(traj[:, 0], label=f'Seq {idx}: cost={costs[idx]:.1f}')
            plt.axhline(y=30.0, color='g', linestyle='--', label='Goal')
            plt.xlabel('Time Step')
            plt.ylabel('X Position')
            plt.title('MPPI Predicted Trajectories - Position')
            plt.legend()
            plt.grid(True)
            
            # Plot 2: Height over time
            plt.subplot(1, 2, 2)
            for idx in best_indices:
                traj = all_trajectories[idx]
                plt.plot(traj[:, 1], label=f'Seq {idx}')
            plt.xlabel('Time Step')
            plt.ylabel('Z Position (Height)')
            plt.title('MPPI Predicted Trajectories - Height')
            plt.legend()
            plt.grid(True)
            
            plt.tight_layout()
            plt.savefig('mppi_trajectories.png')
            plt.close()
        
        # 4. Return the first action of the best sequence
        best_action = best_sequence[0]
        best_cost = costs[best_idx]
        
        return best_action, best_cost



def truck_dynamics_model(state, action, env):
    """
    Simplified dynamics model for the truck.
    Args:
        state: Current state [x_pos, z_pos, x_vel, pitch, roll, ang_vel, dist1, dist2]
        action: Action to take (0, 1, or 2)
        env: Environment instance (for physics simulation)
    
    Returns:
        next_state: Predicted next state
    """
    x_pos, z_pos, x_vel, pitch, roll, ang_vel, dist1, dist2 = state

    velocities = [4, 6, 8]  # slow, medium, fast
    target_velocity = velocities[action]

    acceleration_factor = 0.3
    if action == 2:
        acceleration_factor = 0.4
    x_vel_new = x_vel + acceleration_factor * (target_velocity - x_vel)
    x_pos_new = x_pos + x_vel_new * (1/240)

    min_dist = min(dist1, dist2)

    if action == 2:
        if min_dist < 1.5:
            pitch_new = pitch + 0.12
            z_pos_new = z_pos + 0.05
        else:
            pitch_new = pitch + 0.08
            z_pos_new = z_pos + 0.03
    elif action == 1:
        pitch_new = pitch + 0.02
        z_pos_new = z_pos + 0.01
    else:
        pitch_new = pitch * 0.95
        z_pos_new = z_pos * 0.98

    ang_vel_new = ang_vel * 0.9
    roll_new = roll * 0.95

    dist1_new = max(0, dist1 - x_vel_new * (1/240))
    dist2_new = max(0, dist2 - x_vel_new * (1/240))

    next_state = np.array([
        x_pos_new, z_pos_new, x_vel_new,
        pitch_new, roll_new, ang_vel_new,
        dist1_new, dist2_new
    ], dtype=np.float32)

    return next_state


def cost_function(state, action, goal_x=30.0):
    """
    Cost function for the truck MPC.
    Args:
        state: Current state
        action: Current action
        goal_x: Goal x position (finish line)
    Returns:
        cost: Scalar cost value
    """
    x_pos, z_pos, x_vel, pitch, roll, ang_vel, dist1, dist2 = state
    cost = 0.0
    distance_to_goal = goal_x - x_pos
    cost += distance_to_goal * 5
    cost -= x_vel * 2

    if abs(pitch) > 0.8:
        cost += 1000 * abs(pitch)
    elif abs(pitch) > 0.4:
        cost += 200 * abs(pitch)

    if abs(roll) > 0.8:
        cost += 1000 * abs(roll)
    elif abs(roll) > 0.4:
        cost += 200 * abs(roll)

    if abs(ang_vel) > 3.0:
        cost += 200 * abs(ang_vel)

    min_dist = min(dist1, dist2)

    if z_pos > 0.6 and min_dist > 2.0:
        cost += 300 * (z_pos - 0.6)

    if min_dist < 3.0 and min_dist > 0.05:
        obstacle_dist = min_dist
        if obstacle_dist < 1.0 and z_pos < 0.35:
            cost += 800
        if obstacle_dist > 1.5:
            if action >= 1:
                cost -= 100
            if action == 0:
                cost += 150
        elif obstacle_dist > 0.5:
            if action == 2:
                cost -= 200
            else:
                cost += 300
            if z_pos > 0.45:
                cost -= 150
            else:
                cost += 250
        else:
            if z_pos > 0.45:
                cost -= 300
            else:
                cost += 500
            if action >= 1:
                cost -= 100
    elif min_dist > 5.0 and action == 2:
        cost += 100

    if x_vel < 0.5 and distance_to_goal > 1.0:
        cost += 150

    return cost

def roll_out_trajectory(state, action_sequence, env):
    """
    Simulate a trajectory given an action sequence.
    Args:
        state: Initial state
        action_sequence: Sequence of actions to simulate
        env: Environment instance
    Returns:
        trajectory: List of states
        total_cost: Cumulative cost of the trajectory
    """
    s = state.copy()
    trajectory = [s.copy()]
    H = len(action_sequence)
    total_cost = 0.0
    gamma = 0.99
    discount = 1.0

    for k in range(H):
        action = action_sequence[k]

        # Predict next state using dynamics model
        s = truck_dynamics_model(s, action, env)
        trajectory.append(s.copy())

        # Compute cost
        cost = cost_function(s, action)
        total_cost += cost * discount
        discount *= gamma

    return np.array(trajectory), total_cost


def mpc_action(state, env, H=H, N_seq=N_SEQ, plot=False, plot_best=5):
    action_sequences = np.random.randint(0, ACTION_SIZE, size=(N_seq, H))
    all_trajectories = []
    costs = np.zeros(N_seq)

    for i in range(N_seq):
        trajectory, total_cost = roll_out_trajectory(state, action_sequences[i], env)
        all_trajectories.append(trajectory)
        costs[i] = total_cost

    best_idx = np.argmin(costs)
    best_sequence = action_sequences[best_idx]
    best_action = best_sequence[0]

    if plot:
        best_indices = np.argsort(costs)[:plot_best]
        plt.figure(figsize=(12, 5))

        # Position plot
        plt.subplot(1, 2, 1)
        for idx in best_indices:
            traj = all_trajectories[idx]
            plt.plot(traj[:, 0], label=f'Seq {idx}: cost={costs[idx]:.1f}')
        plt.axhline(y=30.0, color='g', linestyle='--', label='Goal')
        plt.xlabel('Time Step')
        plt.ylabel('X Position')
        plt.title('Predicted Trajectories - Position')
        plt.legend()
        plt.grid(True)

        # Height plot
        plt.subplot(1, 2, 2)
        for idx in best_indices:
            traj = all_trajectories[idx]
            plt.plot(traj[:, 1], label=f'Seq {idx}')
        plt.xlabel('Time Step')
        plt.ylabel('Z Position (Height)')
        plt.title('Predicted Trajectories - Height')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('mpc_trajectories.png')
        plt.close()

    return best_action, costs[best_idx]



def run_episode(env, episode_num, render=True):
    """
    Run a single episode using MPC.
    
    Args:
        env: Environment instance
        episode_num: Current episode number
        render: Whether to render the environment
    
    Returns:
        total_reward: Total reward accumulated
        steps: Number of steps taken
        success: Whether the truck reached the goal
    """
    obs, _ = env.reset()
    total_reward = 0.0
    steps = 0
    success = False
    
    trajectory = []
    
    print(f"\n{'='*60}")
    print(f"Episode {episode_num + 1}")
    print(f"{'='*60}")
    
    for t in range(MAX_STEPS_PER_EPISODE):
        # Use MPC to select action
        plot_trajectories = (t % 100 == 0)  # Plot every 100 steps
        action, predicted_cost = mpc_action(obs, env, H=H, N_seq=N_SEQ, plot=plot_trajectories)
        
        # Log progress every 50 steps
        if t % 50 == 0:
            print(f"Step {t:4d} | Pos: {obs[0]:6.2f} | Vel: {obs[2]:5.2f} | "
                  f"Action: {action} | Pred.Cost: {predicted_cost:8.1f}")
        
        # Execute action in environment
        next_obs, reward, done, _, _ = env.step(action)
        
        trajectory.append([obs, action, reward])
        
        if render:
            env.render()
        
        total_reward += reward
        obs = next_obs
        steps += 1
        
        # Check if reached goal
        if obs[0] >= 30.0:
            success = True
            print(f"\n✓ SUCCESS! Reached goal at step {t}")
            break
        
        if done:
            if obs[0] < 30.0:
                print(f"\n✗ Episode ended early at step {t} (pos: {obs[0]:.2f})")
            break
    
    print(f"\nEpisode Summary:")
    print(f"  Total Reward: {total_reward:.2f}")
    print(f"  Steps: {steps}")
    print(f"  Final Position: {obs[0]:.2f}")
    print(f"  Success: {success}")
    
    return total_reward, steps, success, trajectory


def run_mppi_episode(env, mppi_controller, episode_num, render=True):
    """
    Run a single episode using MPPI controller.
    
    Args:
        env: Environment instance
        mppi_controller: MPPIController instance
        episode_num: Current episode number
        render: Whether to render the environment
    
    Returns:
        total_reward: Total reward accumulated
        steps: Number of steps taken
        success: Whether the truck reached the goal
        trajectory: List of [state, action, reward] tuples
    """
    obs, _ = env.reset()
    total_reward = 0.0
    steps = 0
    success = False
    
    trajectory = []
    
    print(f"\n{'='*60}")
    print(f"MPPI Episode {episode_num + 1}")
    print(f"{'='*60}")
    
    for t in range(MAX_STEPS_PER_EPISODE):
        # Use MPPI to select action
        plot_trajectories = (t % 100 == 0)  # Plot every 100 steps
        action, predicted_cost = mppi_controller.action(obs, env, plot=plot_trajectories)
        
        # Log progress every 50 steps
        if t % 50 == 0:
            print(f"Step {t:4d} | Pos: {obs[0]:6.2f} | Vel: {obs[2]:5.2f} | "
                  f"Action: {action} | Pred.Cost: {predicted_cost:8.1f}")
        
        # Execute action in environment
        next_obs, reward, done, _, _ = env.step(action)
        
        trajectory.append([obs, action, reward])
        
        if render:
            env.render()
        
        total_reward += reward
        obs = next_obs
        steps += 1
        
        # Check if reached goal
        if obs[0] >= 30.0:
            success = True
            print(f"\n✓ SUCCESS! Reached goal at step {t}")
            break
        
        if done:
            if obs[0] < 30.0:
                print(f"\n✗ Episode ended early at step {t} (pos: {obs[0]:.2f})")
            break
    
    print(f"\nEpisode Summary:")
    print(f"  Total Reward: {total_reward:.2f}")
    print(f"  Steps: {steps}")
    print(f"  Final Position: {obs[0]:.2f}")
    print(f"  Success: {success}")
    
    return total_reward, steps, success, trajectory


def plot_episode_results(results):
    """
    Plot results across episodes.
    
    Args:
        results: List of (reward, steps, success) tuples
    """
    rewards = [r[0] for r in results]
    steps = [r[1] for r in results]
    successes = [r[2] for r in results]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Plot rewards
    axes[0].plot(rewards, marker='o')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Total Reward')
    axes[0].set_title('Rewards per Episode')
    axes[0].grid(True)
    
    # Plot steps
    axes[1].plot(steps, marker='o', color='orange')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Steps')
    axes[1].set_title('Steps per Episode')
    axes[1].grid(True)
    
    # Plot success rate
    axes[2].bar(range(len(successes)), successes, color=['green' if s else 'red' for s in successes])
    axes[2].set_xlabel('Episode')
    axes[2].set_ylabel('Success')
    axes[2].set_title('Success per Episode')
    axes[2].set_ylim([0, 1.2])
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig('mpc_episode_results.png')
    plt.close()
    
    print(f"\nOverall Statistics:")
    print(f"  Average Reward: {np.mean(rewards):.2f}")
    print(f"  Average Steps: {np.mean(steps):.2f}")
    print(f"  Success Rate: {sum(successes)}/{len(successes)} ({100*sum(successes)/len(successes):.1f}%)")


def main():
    """
    Main training loop for MPC/MPPI-based truck control.
    """
    # Choose controller type: "MPC" or "MPPI"
    CONTROLLER_TYPE = "MPPI"  # Change this to "MPC" to use random shooting
    
    print("="*60)
    print("Monster Truck Controller")
    print(f"Using {CONTROLLER_TYPE}")
    print("="*60)
    print(f"\nParameters:")
    print(f"  Planning Horizon (H): {H}")
    print(f"  Number of Sequences (N_seq): {N_SEQ}")
    print(f"  Max Episodes: {MAX_EPISODES}")
    print(f"  Max Steps per Episode: {MAX_STEPS_PER_EPISODE}")
    
    # Create environment
    env = SimpleTruckEnv(track_length=30.0, render_mode="human")
    
    # Run episodes
    results = []
    
    if CONTROLLER_TYPE == "MPPI":
        print("\n📊 Using MPPI Controller (maintains mean sequence)")
        # Initialize MPPI controller once for all episodes
        mppi = MPPIController(H=H, N_seq=N_SEQ, sigma=0.6)
        
        for episode in range(MAX_EPISODES):
            reward, steps, success, trajectory = run_mppi_episode(env, mppi, episode, render=True)
            results.append((reward, steps, success))
            
            # Reset the controller's mean sequence between episodes
            mppi.U_mean = np.ones(H, dtype=int)
    
    else:  # MPC Random Shooting
        print("\n📊 Using MPC Random Shooting (no persistence)")
        for episode in range(MAX_EPISODES):
            reward, steps, success, trajectory = run_episode(env, episode, render=True)
            results.append((reward, steps, success))
    
    env.close()
    
    # Plot results
    plot_episode_results(results)
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)


if __name__ == "__main__":
    main()

"""
Cost Function Explanation:

This function evaluates the "cost" (i.e., how bad) a given state-action pair is for the truck.
Lower cost is better. The MPPI/MPC controller uses this cost to choose actions that
minimize the overall trajectory cost. Here's a breakdown of each term:

1. Progress Toward Goal:
   - `distance_to_goal = goal_x - x_pos`
   - Cost += 5 * distance_to_goal
   - Encourages the truck to move forward toward the finish line.
   - The further from the goal, the higher the cost.

2. Forward Velocity:
   - Cost -= 2 * x_vel
   - Rewards the truck for moving forward faster.
   - Promotes efficiency and avoids being stuck.

3. Pitch Penalty (Prevent flipping forward/backward):
   - If abs(pitch) > 0.8: massive penalty (1000 * pitch)
   - Else if abs(pitch) > 0.4: medium penalty (200 * pitch)
   - Prevents the truck from flipping over during jumps or wheelies.

4. Roll Penalty (Prevent tipping sideways):
   - Similar to pitch: large penalty if rolling too much
   - Ensures truck stays upright and avoids crashes.

5. Angular Velocity:
   - If abs(ang_vel) > 3.0: penalty of 200 * ang_vel
   - Penalizes spinning out or uncontrolled rotations.

6. Height Off the Ground:
   - If z_pos > 0.6 and min_dist_to_obstacle > 2.0: penalty
   - Discourages unnecessary wheelies far from obstacles.

7. Obstacle Clearance Strategy:
   - min_dist = min(dist1, dist2)
   - If an obstacle is approaching (0.05 < min_dist < 3.0):
       - Very close (<1.0) and too low: huge penalty (will hit obstacle)
       - Far (>1.5) and action is slow: small penalty
       - Medium or fast: small reward
       - Close (0.5–1.5): must lift front wheel using fast speed
       - Reward for good timing (high enough, fast enough)
       - Penalty if too slow or too low
   - This ensures the truck uses the correct speed and wheelie height to clear obstacles.

8. Discourage unnecessary wheelies:
   - If min_dist > 5.0 and action == 2 (fast): small penalty
   - Prevents high wheelies when not needed.

9. Stuck Truck Penalty:
   - If x_vel < 0.5 and distance_to_goal > 1.0: penalty
   - Encourages truck to keep moving toward the goal.

Summary:
- The cost function balances forward progress, speed, stability (pitch/roll), obstacle
  clearance, and minimizing dangerous wheelies.
- Controllers like MPPI/MPC use it to select sequences of actions that achieve the
  goal safely and efficiently.
"""


# A SMALL HORIZON WORKS THE BEST !!!!!!!!