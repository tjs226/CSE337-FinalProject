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

    
# HYPERPARAMETERS 
STATE_SIZE = 6
ACTION_SIZE = 3
GAMMA = 0.99
ALPHA = 0.0001          
EPSILON = 1.0           
EPSILON_MIN = 0.05      
EPSILON_DECAY = 0.9985  
NUM_EPISODES = 5000
BATCH_SIZE = 64
REPLAY_BUFFER_SIZE = 50000
MAX_STEPS_PER_EPISODE = 10000
TARGET_UPDATE_FREQ = 20  # Less frequent updates 
TRAINING = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# NEURAL NETWORK
class QNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.fc1 = nn.Linear(state_size, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, action_size)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight)
        nn.init.xavier_uniform_(self.fc4.weight)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        return self.fc4(x)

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
    q_net = QNetwork(STATE_SIZE, ACTION_SIZE).to(device)
    target_q_net = QNetwork(STATE_SIZE, ACTION_SIZE).to(device)
    target_q_net.load_state_dict(q_net.state_dict())
    target_q_net.eval()
    
    optimizer = optim.Adam(q_net.parameters(), lr=ALPHA)
    loss_fn = nn.MSELoss()
    
    # CREATE EMPTY REPLAY BUFFER 
    replay_buffer = deque(maxlen=REPLAY_BUFFER_SIZE)

    env = SimpleTruckEnv(track_length=30.0, render_mode=None) # make this 'human' to view
    epsilon = EPSILON
    rewards_list = []
    success_count = 0
    recent_successes = deque(maxlen=100)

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
            print(f"Episode {episode}: Updated target network")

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
            print(f".  Episode {episode} Summary:")
            print(f"   Average Reward (last 100): {avg_reward_last_100:.2f}")
            print(f"   Success Rate (last 100): {success_rate:.1f}%")
            print(f"   Total Successes: {success_count}")
            print(f"   Epsilon: {epsilon:.3f}")
            print(f"   Replay Buffer Size: {len(replay_buffer)}")
    env.close()


if __name__ == "__main__":
    main()

