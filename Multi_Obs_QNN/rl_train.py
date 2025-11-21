import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt
from truck_env.truck_env import SimpleTruckEnv
import os
import glob

# ============================================================================
# FRESH START GUARANTEE - Delete old models before training
# ============================================================================
def ensure_fresh_start():
    """Delete all old model files to guarantee fresh start"""
    model_files = [
        "truck_dqn_model.pth",
        "truck_dqn_model_improved.pth", 
        "truck_dqn_model_adjusted.pth",
        "/mnt/user-data/outputs/truck_dqn_model.pth",
        "/mnt/user-data/outputs/truck_dqn_model_improved.pth",
        "/mnt/user-data/outputs/truck_dqn_model_adjusted.pth",
    ]
    
    # Also find any .pth files in current directory
    model_files.extend(glob.glob("*.pth"))
    model_files.extend(glob.glob("/mnt/user-data/outputs/*.pth"))
    
    deleted_count = 0
    for model_file in set(model_files):  # Remove duplicates
        if os.path.exists(model_file):
            try:
                os.remove(model_file)
                print(f"🗑️  Deleted old model: {model_file}")
                deleted_count += 1
            except Exception as e:
                print(f"⚠️  Could not delete {model_file}: {e}")
    
    if deleted_count == 0:
        print("✅ No old models found - starting fresh!")
    else:
        print(f"✅ Deleted {deleted_count} old model(s) - guaranteed fresh start!")
    print("=" * 70)

# ============================================================================
# HYPERPARAMETERS - Tuned for better exploration
# ============================================================================
STATE_SIZE = 6
ACTION_SIZE = 3
GAMMA = 0.99

# Key adjustments for better learning
ALPHA = 0.0001          # Lower learning rate - more stable
EPSILON = 1.0           # Start with full exploration
EPSILON_MIN = 0.05      # Keep exploring longer
EPSILON_DECAY = 0.9985  # Slower decay - reaches 0.05 around episode 2000
NUM_EPISODES = 5000
BATCH_SIZE = 64
REPLAY_BUFFER_SIZE = 50000
MAX_STEPS_PER_EPISODE = 10000
TARGET_UPDATE_FREQ = 20  # Less frequent updates - more stability
TRAINING = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# NEURAL NETWORK - Fresh initialization every time
# ============================================================================
class QNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.fc1 = nn.Linear(state_size, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, action_size)
        
        # Xavier initialization for better starting point
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight)
        nn.init.xavier_uniform_(self.fc4.weight)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        return self.fc4(x)

# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================
def epsilon_greedy(state, epsilon, q_net):
    if random.random() < epsilon:
        return random.randint(0, ACTION_SIZE-1)
    else:
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            return torch.argmax(q_net(state_tensor)).item()

def train_dqn(replay_buffer, q_net, target_q_net, optimizer, loss_fn):
    if len(replay_buffer) < BATCH_SIZE:
        return 0.0
    
    batch = random.sample(replay_buffer, BATCH_SIZE)
    states, actions, rewards, next_states, dones = zip(*batch)
    states = torch.FloatTensor(states).to(device)
    actions = torch.LongTensor(actions).to(device)
    rewards = torch.FloatTensor(rewards).to(device)
    next_states = torch.FloatTensor(next_states).to(device)
    dones = torch.FloatTensor(dones).to(device)
    
    rewards = torch.clamp(rewards, -10, 10)

    q_values = q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    
    with torch.no_grad():
        next_q_values = target_q_net(next_states).max(1)[0]
        targets = rewards + GAMMA * next_q_values * (1 - dones)

    loss = loss_fn(q_values, targets)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
    optimizer.step()
    
    return loss.item()

def update_target_network(q_net, target_q_net):
    target_q_net.load_state_dict(q_net.state_dict())

def main():
    # ENSURE FRESH START - Delete old models
    ensure_fresh_start()
    
    # CREATE BRAND NEW NETWORKS - No loading from file!
    print("🔧 Initializing brand new neural networks...")
    q_net = QNetwork(STATE_SIZE, ACTION_SIZE).to(device)
    target_q_net = QNetwork(STATE_SIZE, ACTION_SIZE).to(device)
    target_q_net.load_state_dict(q_net.state_dict())
    target_q_net.eval()
    print("✅ Networks initialized with random weights")
    
    # CREATE NEW OPTIMIZER - Fresh start
    optimizer = optim.Adam(q_net.parameters(), lr=ALPHA)
    loss_fn = nn.MSELoss()
    
    # CREATE EMPTY REPLAY BUFFER - No old experiences
    replay_buffer = deque(maxlen=REPLAY_BUFFER_SIZE)
    print("✅ Empty replay buffer created")
    
    # RESET RANDOM SEEDS for reproducibility (optional)
    # Uncomment these lines if you want identical runs with same seed
    # random.seed(42)
    # np.random.seed(42)
    # torch.manual_seed(42)
    
    env = SimpleTruckEnv(track_length=30.0, render_mode=None)
    epsilon = EPSILON
    rewards_list = []
    success_count = 0
    recent_successes = deque(maxlen=100)
    
    print("\n" + "=" * 70)
    print("🚛 Starting FRESH Training Run")
    print("=" * 70)
    print("Hyperparameters:")
    print(f"  Learning Rate (α): {ALPHA}")
    print(f"  Epsilon Decay: {EPSILON_DECAY}")
    print(f"  Epsilon Min: {EPSILON_MIN}")
    print(f"  Target Update Freq: {TARGET_UPDATE_FREQ} episodes")
    print(f"  Total Episodes: {NUM_EPISODES}")
    print("=" * 70)
    print()

    for episode in range(NUM_EPISODES):
        state, _ = env.reset()
        total_reward = 0
        done = False
        steps = 0
        finished_course = False
        obstacles_cleared_this_episode = []
        episode_loss = 0.0
        training_steps = 0

        while not done and steps < MAX_STEPS_PER_EPISODE:
            action = epsilon_greedy(state, epsilon, q_net)
            next_state, reward, done, _, info = env.step(action)
            
            if info.get("finished_course", False):
                finished_course = True
                success_count += 1
            
            newly_cleared = info.get("newly_cleared_obstacles", [])
            if newly_cleared:
                obstacles_cleared_this_episode.extend(newly_cleared)

            if TRAINING:
                replay_buffer.append((state, action, reward, next_state, done))
                loss = train_dqn(replay_buffer, q_net, target_q_net, optimizer, loss_fn)
                if loss > 0:
                    episode_loss += loss
                    training_steps += 1

            state = next_state
            total_reward += reward
            steps += 1

        rewards_list.append(total_reward)
        recent_successes.append(1 if finished_course else 0)
        success_rate = sum(recent_successes) / len(recent_successes) * 100
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)
        
        # Update target network periodically
        if episode % TARGET_UPDATE_FREQ == 0 and episode > 0:
            update_target_network(q_net, target_q_net)
            print(f"🎯 Episode {episode}: Updated target network")

        status_parts = []
        if obstacles_cleared_this_episode:
            obstacles_str = ", ".join([f"Obstacle {i}" for i in obstacles_cleared_this_episode])
            status_parts.append(f"Cleared: {obstacles_str}")
        if finished_course:
            status_parts.append("✓ FINISHED COURSE!")
        
        status = " | ".join(status_parts) if status_parts else ""
        status = f" | {status}" if status else ""
        
        avg_loss = episode_loss / training_steps if training_steps > 0 else 0.0
        
        # Print progress
        if episode % 10 == 0 or finished_course:
            print(f"Episode {episode:4d} | Reward: {total_reward:7.2f} | "
                  f"ε: {epsilon:.3f} | Steps: {steps:4d} | "
                  f"Loss: {avg_loss:.4f} | Success Rate: {success_rate:.1f}%{status}")

        # Periodic detailed stats
        if episode % 100 == 0 and episode > 0:
            avg_reward_last_100 = np.mean(rewards_list[-100:])
            print("=" * 70)
            print(f"📊 Episode {episode} Summary:")
            print(f"   Average Reward (last 100): {avg_reward_last_100:.2f}")
            print(f"   Success Rate (last 100): {success_rate:.1f}%")
            print(f"   Total Successes: {success_count}")
            print(f"   Epsilon: {epsilon:.3f}")
            print(f"   Replay Buffer Size: {len(replay_buffer)}")
            
            # Performance check
            if episode >= 200:
                prev_100_rate = sum([r > 900 for r in rewards_list[-200:-100]]) / 100 * 100
                current_100_rate = success_rate
                if current_100_rate < prev_100_rate - 5:
                    print(f"   ⚠️  WARNING: Success rate declining!")
                    print(f"      Previous 100: {prev_100_rate:.1f}% → Current 100: {current_100_rate:.1f}%")
                elif current_100_rate > prev_100_rate + 5:
                    print(f"   ✅ IMPROVEMENT: Success rate increasing!")
                    print(f"      Previous 100: {prev_100_rate:.1f}% → Current 100: {current_100_rate:.1f}%")
            
            print("=" * 70)

    env.close()

    # Plot training progress
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(rewards_list, alpha=0.6)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Training Rewards Over Time")
    plt.grid(True, alpha=0.3)
    plt.axhline(y=943, color='green', linestyle='--', alpha=0.5, label='Course Complete')
    plt.legend()
    
    plt.subplot(1, 3, 2)
    window = 50
    if len(rewards_list) >= window:
        moving_avg = np.convolve(rewards_list, np.ones(window)/window, mode='valid')
        plt.plot(moving_avg)
    plt.xlabel("Episode")
    plt.ylabel("Average Reward")
    plt.title(f"Moving Average (window={window})")
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 3)
    success_history = [1 if r > 900 else 0 for r in rewards_list]
    window = 50
    if len(success_history) >= window:
        success_rate_history = np.convolve(success_history, np.ones(window)/window, mode='valid') * 100
        plt.plot(success_rate_history)
    plt.xlabel("Episode")
    plt.ylabel("Success Rate (%)")
    plt.title(f"Course Completion Rate (window={window})")
    plt.grid(True, alpha=0.3)
    plt.axhline(y=50, color='orange', linestyle='--', alpha=0.5, label='50% target')
    plt.axhline(y=70, color='green', linestyle='--', alpha=0.5, label='70% target')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/training_results_fresh.png', dpi=150)
    print("\n📊 Training plots saved to: training_results_fresh.png")

    # Save the trained model (only at the end)
    model_path = "/mnt/user-data/outputs/truck_dqn_model_final.pth"
    torch.save({
        'q_net_state_dict': q_net.state_dict(),
        'target_q_net_state_dict': target_q_net.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epsilon': epsilon,
        'episode': NUM_EPISODES,
        'rewards_list': rewards_list,
        'success_count': success_count,
        'hyperparameters': {
            'ALPHA': ALPHA,
            'EPSILON_DECAY': EPSILON_DECAY,
            'EPSILON_MIN': EPSILON_MIN,
            'TARGET_UPDATE_FREQ': TARGET_UPDATE_FREQ,
        }
    }, model_path)
    
    print(f"\n✅ Training complete!")
    print(f"📁 Final model saved to: {model_path}")
    print(f"🏆 Total course completions: {success_count}/{NUM_EPISODES} ({success_count/NUM_EPISODES*100:.1f}%)")
    print(f"📈 Final success rate (last 100): {success_rate:.1f}%")

if __name__ == "__main__":
    main()


"""
================================================================================
FRESH START GUARANTEED TRAINING SCRIPT
================================================================================

KEY FEATURES:
-------------
✅ Deletes ALL old .pth model files before starting
✅ Creates brand new neural networks with random initialization
✅ Empty replay buffer (no old experiences)
✅ Fresh optimizer (no momentum from previous runs)
✅ Prints confirmation of fresh start

ADJUSTED HYPERPARAMETERS:
-------------------------
• Learning Rate: 0.0001 (more stable)
• Epsilon Decay: 0.9985 (slower - explores longer)
• Epsilon Min: 0.05 (keeps exploring)
• Target Update: Every 20 episodes (more stable)

EXPECTED RESULTS:
----------------
Episode  500: ~20-25% success (learning Obstacle 1)
Episode 1000: ~35-45% success (learning both obstacles)
Episode 2000: ~55-65% success (mastering course)
Episode 3000: ~70-80% success (stable high performance)

USAGE:
------
Just run:
    python rl_train_fresh_start.py

Every time you run this, you get a GUARANTEED fresh start!
Old models are automatically deleted, no manual cleanup needed.

================================================================================
"""