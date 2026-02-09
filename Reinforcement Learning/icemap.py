import gymnasium as gym
import numpy as np

# Create the FrozenLake environment
env = gym.make("FrozenLake-v1", is_slippery=False)  # Deterministic for learning
state_space = env.observation_space.n
action_space = env.action_space.n

# Initialize Q-table with zeros
Q = np.zeros((state_space, action_space))

# Hyperparameters
alpha = 0.1      # Learning rate
gamma = 0.99     # Discount factor
epsilon = 1.0    # Exploration rate
epsilon_decay = 0.99
episodes = 200

# Training loop
for episode in range(episodes):
    state, _ = env.reset()
    done = False
    
    while not done:
        # Choose action: exploration vs exploitation
        if np.random.random() < epsilon:
            action = env.action_space.sample()  # Explore
        else:
            action = np.argmax(Q[state])        # Exploit learned values
        
        next_state, reward, done, truncated, _ = env.step(action)
        
        # Update Q-table using Q-learning formula
        Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state]) - Q[state, action])
        
        state = next_state
    
    # Decay epsilon
    epsilon *= epsilon_decay

# Test the learned policy
state, _ = env.reset()
done = False
env.render()
while not done:
    action = np.argmax(Q[state])
    state, reward, done, truncated, _ = env.step(action)
    env.render()

env.close()
