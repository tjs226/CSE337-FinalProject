import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt
from truck_env.truck_env import SimpleTruckEnv

STATE_SIZE = 6 # 6 dim. state vector
ACTION_SIZE = 3 # 3 speeds (no breaking)
GAMMA = 0.99
ALPHA = 0.001
EPSILON = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.995
NUM_EPISODES = 5000
BATCH_SIZE = 64
REPLAY_BUFFER_SIZE = 50000
MAX_STEPS_PER_EPISODE = 1000
TRAINING = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class QNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.fc1 = nn.Linear(state_size, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

q_net = QNetwork(STATE_SIZE, ACTION_SIZE).to(device)
optimizer = optim.Adam(q_net.parameters(), lr=ALPHA)
loss_fn = nn.MSELoss()
replay_buffer = deque(maxlen=REPLAY_BUFFER_SIZE)

def epsilon_greedy(state, epsilon):
    if random.random() < epsilon:
        return random.randint(0, ACTION_SIZE-1)
    else:
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            return torch.argmax(q_net(state_tensor)).item()

def train_dqn():
    if len(replay_buffer) < BATCH_SIZE:
        return
    batch = random.sample(replay_buffer, BATCH_SIZE)
    states, actions, rewards, next_states, dones = zip(*batch)
    states = torch.FloatTensor(states).to(device)
    actions = torch.LongTensor(actions).to(device)
    rewards = torch.FloatTensor(rewards).to(device)
    next_states = torch.FloatTensor(next_states).to(device)
    dones = torch.FloatTensor(dones).to(device)

    q_values = q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        next_q_values = q_net(next_states).max(1)[0]
    targets = rewards + GAMMA * next_q_values * (1 - dones)

    loss = loss_fn(q_values, targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

def main():
    env = SimpleTruckEnv(track_length=20.0, render_mode="human")
    epsilon = EPSILON
    rewards_list = []

    for episode in range(NUM_EPISODES):
        state, _ = env.reset()
        total_reward = 0
        done = False
        steps = 0

        while not done and steps < MAX_STEPS_PER_EPISODE:
            action = epsilon_greedy(state, epsilon)
            next_state, reward, done, _, _ = env.step(action)

            if TRAINING:
                replay_buffer.append((state, action, reward, next_state, done))
                train_dqn()

            state = next_state
            total_reward += reward
            steps += 1
            env.render()

        rewards_list.append(total_reward)
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)

        print(f"Episode {episode} | Reward: {total_reward:.2f} | Epsilon: {epsilon:.3f}")

    env.close()

    plt.plot(rewards_list)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("QNN Single Obs")
    plt.show()

if __name__ == "__main__":
    main()
