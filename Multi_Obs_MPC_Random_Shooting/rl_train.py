import numpy as np
import matplotlib.pyplot as plt
from truck_env.truck_env import SimpleTruckEnv

# MPC Parameters  
H = 60  # Planning horizon (increased to see obstacles earlier)
N_SEQ = 200  # Number of random action sequences (increased for better optimization)
MAX_EPISODES = 10  # Number of episodes to test
MAX_STEPS_PER_EPISODE = 3000

ACTION_SIZE = 3  # 3 speeds: slow (0), medium (1), fast (2)


def truck_dynamics_model(state, action, env):
    """
    Simplified dynamics model for the truck.
    
    Args:
        state: Current state [x_pos, z_pos, x_vel, pitch, roll, ang_vel, dist1, dist2, dist3]
        action: Action to take (0, 1, or 2)
        env: Environment instance (for physics simulation)
    
    Returns:
        next_state: Predicted next state
    """
    x_pos, z_pos, x_vel, pitch, roll, ang_vel, dist1, dist2, dist3 = state
    
    # Velocity predictions based on action
    velocities = [4, 6, 8]  # slow, medium, fast
    target_velocity = velocities[action]
    
    # Simple physics approximation
    # Acceleration towards target velocity
    acceleration_factor = 0.3
    if action == 2:  # Fast speed accelerates quicker
        acceleration_factor = 0.4
    x_vel_new = x_vel + acceleration_factor * (target_velocity - x_vel)
    
    # Position update
    x_pos_new = x_pos + x_vel_new * (1/240)  # Using env time step
    
    # Height and orientation changes (simplified)
    # Check if near an obstacle
    min_dist = min(dist1, dist2, dist3)
    
    # Fast speed (action 2) causes wheelies - MORE pronounced near obstacles
    if action == 2:
        if min_dist < 1.5:  # Near obstacle, wheelie is stronger
            pitch_new = pitch + 0.12  # Strong nose-up
            z_pos_new = z_pos + 0.05  # Significant lift
        else:
            pitch_new = pitch + 0.08  # Normal wheelie
            z_pos_new = z_pos + 0.03
    elif action == 1:
        pitch_new = pitch + 0.02  # Medium speed also causes some pitch
        z_pos_new = z_pos + 0.01
    else:
        pitch_new = pitch * 0.95  # Damping back to level
        z_pos_new = z_pos * 0.98  # Settling back down
    
    # Angular velocity damping
    ang_vel_new = ang_vel * 0.9
    
    # Roll damping
    roll_new = roll * 0.95
    
    # Update distances to obstacles (they get closer as we move forward)
    dist1_new = max(0, dist1 - x_vel_new * (1/240))
    dist2_new = max(0, dist2 - x_vel_new * (1/240))
    dist3_new = max(0, dist3 - x_vel_new * (1/240))
    
    next_state = np.array([
        x_pos_new, z_pos_new, x_vel_new, 
        pitch_new, roll_new, ang_vel_new,
        dist1_new, dist2_new, dist3_new
    ])
    
    return next_state


def cost_function(state, action, goal_x=30.0):
    """
    Cost function for the truck MPC.
    Lower cost is better.
    
    Args:
        state: Current state
        action: Current action
        goal_x: Goal x position (finish line)
    
    Returns:
        cost: Scalar cost value
    """
    x_pos, z_pos, x_vel, pitch, roll, ang_vel, dist1, dist2, dist3 = state
    
    cost = 0.0
    
    # Primary objective: progress toward goal
    distance_to_goal = goal_x - x_pos
    cost += distance_to_goal * 5
    
    # Encourage forward velocity (but not too much)
    cost -= x_vel * 2
    
    # HEAVILY penalize ANY significant pitch (prevent flipping)
    if abs(pitch) > 0.8:
        cost += 1000 * abs(pitch)
    elif abs(pitch) > 0.4:
        cost += 200 * abs(pitch)
    
    # HEAVILY penalize roll (tipping sideways)
    if abs(roll) > 0.8:
        cost += 1000 * abs(roll)
    elif abs(roll) > 0.4:
        cost += 200 * abs(roll)
    
    # Penalize high angular velocity (spinning out)
    if abs(ang_vel) > 3.0:
        cost += 200 * abs(ang_vel)
    
    # Penalize being too high off ground (wheelie too much) when far from obstacles
    min_dist = min(dist1, dist2, dist3)
    if z_pos > 0.6 and min_dist > 2.0:
        cost += 300 * (z_pos - 0.6)
    
    # CRITICAL: Obstacle clearance strategy
    if min_dist < 3.0 and min_dist > 0.05:  # Obstacle is approaching
        obstacle_dist = min_dist
        
        # Predict if we're going to hit the obstacle
        # If we're close to obstacle but NOT high enough, BIG penalty
        if obstacle_dist < 1.0 and z_pos < 0.35:
            cost += 800  # MASSIVE penalty for predicted collision
        
        # When far from obstacle (3.0 - 1.5): prepare by going medium/fast speed
        if obstacle_dist > 1.5:
            if action >= 1:  # Medium or fast
                cost -= 100  # Reward building speed
            if action == 0:  # Slow
                cost += 150  # Penalize being too slow to clear it
        
        # When close to obstacle (1.5 - 0.5): need to be lifting
        elif obstacle_dist > 0.5:
            # MUST use fast speed to get wheelie
            if action == 2:
                cost -= 200  # Strong reward for fast speed
            else:
                cost += 300  # Strong penalty for not going fast
            
            # MUST be getting height
            if z_pos > 0.45:
                cost -= 150  # Reward for lifting front wheels
            else:
                cost += 250  # Penalize for being too low
        
        # When very close (< 0.5): maintain height over obstacle
        else:
            if z_pos > 0.45:
                cost -= 300  # BIG reward for being high
            else:
                cost += 500  # BIG penalty for being low (will hit obstacle)
            
            # Keep speed up
            if action >= 1:
                cost -= 100
    
    # Penalize using fast speed when NO obstacles nearby
    elif min_dist > 5.0 and action == 2:
        cost += 100  # Discourage unnecessary wheelies
    
    # Penalize being stuck (low velocity when not at goal)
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
    gamma = 0.99  # Discount factor
    discount = 1.0
    
    for k in range(H):
        action = action_sequence[k]
        
        # Predict next state using dynamics model
        s = truck_dynamics_model(s, action, env)
        trajectory.append(s.copy())
        
        # Accumulate discounted cost
        cost = cost_function(s, action)
        total_cost += cost * discount
        discount *= gamma
    
    return np.array(trajectory), total_cost


def mpc_action(state, env, H=H, N_seq=N_SEQ, plot=False, plot_best=5):
    """
    Model Predictive Control using Random Shooting.
    
    Args:
        state: Current state
        env: Environment instance
        H: Planning horizon
        N_seq: Number of random sequences to sample
        plot: Whether to plot trajectories
        plot_best: Number of best trajectories to plot
    
    Returns:
        best_action: Optimal action to take
        predicted_cost: Cost of best trajectory
    """
    # 1. Sample random action sequences
    # Each action is discrete: 0 (slow), 1 (medium), 2 (fast)
    action_sequences = np.random.randint(0, ACTION_SIZE, size=(N_seq, H))
    
    # 2. Roll out all trajectories and compute costs
    all_trajectories = []
    costs = np.zeros(N_seq)
    
    for i in range(N_seq):
        trajectory, total_cost = roll_out_trajectory(state, action_sequences[i], env)
        all_trajectories.append(trajectory)
        costs[i] = total_cost
    
    # 3. Select best trajectories (lowest cost)
    best_indices = np.argsort(costs)[:plot_best]
    
    # Plotting (optional)
    if plot:
        plt.figure(figsize=(12, 5))
        
        # Plot 1: Position over time
        plt.subplot(1, 2, 1)
        for idx in best_indices:
            traj = all_trajectories[idx]
            plt.plot(traj[:, 0], label=f'Seq {idx}: cost={costs[idx]:.1f}')
        plt.axhline(y=30.0, color='g', linestyle='--', label='Goal')
        plt.xlabel('Time Step')
        plt.ylabel('X Position')
        plt.title('Random Shooting MPC - Position')
        plt.legend()
        plt.grid(True)
        
        # Plot 2: Height (z_pos) over time
        plt.subplot(1, 2, 2)
        for idx in best_indices:
            traj = all_trajectories[idx]
            plt.plot(traj[:, 1], label=f'Seq {idx}')
        plt.xlabel('Time Step')
        plt.ylabel('Z Position (Height)')
        plt.title('Random Shooting MPC - Height')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('mpc_trajectories.png')
        plt.close()
    
    # 4. Return the first action of the best sequence
    best_sequence = action_sequences[best_indices[0]]
    best_action = best_sequence[0]
    
    return best_action, costs[best_indices[0]]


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
        trajectory: Episode trajectory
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
    Main training loop for Random Shooting MPC-based truck control.
    """
    print("="*60)
    print("Monster Truck MPC Controller")
    print("Using Random Shooting MPC")
    print("="*60)
    print(f"\nMPC Parameters:")
    print(f"  Planning Horizon (H): {H}")
    print(f"  Number of Sequences (N_seq): {N_SEQ}")
    print(f"  Max Episodes: {MAX_EPISODES}")
    print(f"  Max Steps per Episode: {MAX_STEPS_PER_EPISODE}")
    
    # Create environment
    env = SimpleTruckEnv(track_length=30.0, render_mode="human")
    
    # Run episodes
    results = []
    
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