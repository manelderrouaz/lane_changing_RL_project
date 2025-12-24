# actions = left lane change, right lane change , lane keeping 
# states = ? 
# reward = ? 
# proba transitions = ?  
"""
FINAL FIXED Q-Learning Training - Addresses SUMO Collision Prevention

KEY FIX: SUMO prevents collisions by default. We detect "near-collision" states:
- Vehicle gets very close to obstacle (<5m)
- Vehicle speed drops to near zero (stuck)
- This is treated as collision for learning purposes
"""

import traci
import numpy as np
import pickle
import matplotlib.pyplot as plt
from collections import defaultdict

class QLearningAgent:
    """Q-Learning agent with proper collision handling for SUMO."""
    
    def __init__(self, learning_rate=0.2, discount_factor=0.85, 
                 epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.995):
        self.q_table = defaultdict(lambda: np.zeros(3))
        self.alpha = learning_rate      # Higher for faster learning
        self.gamma = discount_factor    # Slightly lower for near-term focus
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.actions = [0, 1, 2]
        self.action_names = ["KEEP_LANE", "CHANGE_LEFT", "CHANGE_RIGHT"]
        self.episode_rewards = []
        self.episode_lengths = []
        self.collisions = []
        self.successful_episodes = []
        
    def get_state(self, ego_id):
        """Extract state from SUMO environment."""
        try:
            current_lane = traci.vehicle.getLaneIndex(ego_id)
            position = traci.vehicle.getLanePosition(ego_id)
        except traci.exceptions.TraCIException:
            return None
        
        all_vehicles = list(traci.vehicle.getIDList())
        if ego_id in all_vehicles:
            all_vehicles.remove(ego_id)
        
        obstacle_current_lane = 1000.0
        obstacle_other_lane = 1000.0
        other_lane = 1 - current_lane
        
        for veh_id in all_vehicles:
            try:
                veh_lane = traci.vehicle.getLaneIndex(veh_id)
                veh_position = traci.vehicle.getLanePosition(veh_id)
                distance = veh_position - position
                
                if distance > -5:
                    if veh_lane == current_lane:
                        obstacle_current_lane = min(obstacle_current_lane, distance)
                    elif veh_lane == other_lane:
                        obstacle_other_lane = min(obstacle_other_lane, distance)
            except traci.exceptions.TraCIException:
                continue
        
        def discretize_distance(dist):
            if dist < 10:
                return 0  # Critical
            elif dist < 20:
                return 1  # Very close
            elif dist < 40:
                return 2  # Close
            elif dist < 80:
                return 3  # Medium
            else:
                return 4  # Far
        
        state = (
            current_lane,
            discretize_distance(obstacle_current_lane),
            discretize_distance(obstacle_other_lane)
        )
        
        return state
    
    def get_valid_actions(self, state):
        """Return only valid actions for current state."""
        current_lane = state[0]
        valid_actions = [0]
        
        if current_lane == 0:
            valid_actions.append(1)
        elif current_lane == 1:
            valid_actions.append(2)
        
        return valid_actions
    
    def choose_action(self, state):
        """Choose action using epsilon-greedy with valid actions only."""
        valid_actions = self.get_valid_actions(state)
        
        if np.random.random() < self.epsilon:
            action = np.random.choice(valid_actions)
        else:
            q_values = self.q_table[state]
            valid_q_values = [(action, q_values[action]) for action in valid_actions]
            action = max(valid_q_values, key=lambda x: x[1])[0]
        
        return action
    
    def execute_action(self, ego_id, action):
        """Execute action with faster lane changes."""
        try:
            current_lane = traci.vehicle.getLaneIndex(ego_id)
            
            if action == 0:
                pass
            elif action == 1 and current_lane == 0:
                traci.vehicle.changeLane(ego_id, 1, 2.5)  # 2.5 seconds
            elif action == 2 and current_lane == 1:
                traci.vehicle.changeLane(ego_id, 0, 2.5)
        except traci.exceptions.TraCIException:
            pass
    
    def check_collision_or_stuck(self, ego_id, obstacle_distance, speed):
        """
        CRITICAL FIX: Detect collision-like states in SUMO.
        
        SUMO prevents actual collisions, so we detect:
        1. Vehicle is very close to obstacle (<5m)
        2. Vehicle speed has dropped significantly (<2 m/s)
        3. This means SUMO stopped the vehicle = "collision"
        """
        # Very close and moving slowly = stuck/collision
        if obstacle_distance < 5 and speed < 2.0:
            return True
        
        # Extremely close = imminent collision
        if obstacle_distance < 3:
            return True
        
        return False
    
    def calculate_reward(self, ego_id, action, prev_position, prev_state, 
                        obstacle_distance, prev_speed):
        """
        IMPROVED reward function that works with SUMO's collision prevention.
        """
        reward = 0
        done = False
        
        try:
            current_position = traci.vehicle.getLanePosition(ego_id)
            current_lane = traci.vehicle.getLaneIndex(ego_id)
            speed = traci.vehicle.getSpeed(ego_id)
        except traci.exceptions.TraCIException:
            return -200, True  # Vehicle removed = crash
        
        # CRITICAL: Check for stuck/collision state
        if self.check_collision_or_stuck(ego_id, obstacle_distance, speed):
            reward = -200  # Huge penalty for getting stuck
            done = True
            return reward, done
        
        # Strong reward for forward progress
        progress = current_position - prev_position
        if progress > 0:
            reward += progress * 1.5  # Strong progress incentive
        else:
            # Penalty for not moving
            reward -= 5
        
        # Get current state
        state = self.get_state(ego_id)
        if state is None:
            return -200, True
        
        current_lane_state, obstacle_ahead_state, obstacle_other_state = state
        
        # Penalty for invalid actions
        if action == 1 and prev_state[0] == 1:
            reward -= 50
        elif action == 2 and prev_state[0] == 0:
            reward -= 50
        
        # IMPROVED: Reward smart lane changes
        if action != 0:  # Lane change
            if obstacle_ahead_state <= 1:  # Critical/very close
                reward += 30  # Big reward for avoiding danger
            elif obstacle_ahead_state == 2:  # Close
                reward += 15  # Good preemptive move
            else:
                reward -= 8  # Penalty for unnecessary change
        
        # Reward for maintaining good speed
        if speed > 8:
            reward += 1.0
        elif speed < 5:
            reward -= 2  # Penalty for slowing down too much
        
        # Extra penalty for dangerous proximity
        if obstacle_ahead_state == 0:  # Critical distance
            reward -= 15  # Strong danger penalty
        
        # Success bonus
        if current_position > 1000:
            reward += 150  # Huge success bonus
            done = True
        
        return reward, done
    
    def update_q_value(self, state, action, reward, next_state, done):
        """Standard Q-learning update."""
        if next_state is None:
            next_state = state
        
        current_q = self.q_table[state][action]
        
        if done:
            target_q = reward
        else:
            valid_next_actions = self.get_valid_actions(next_state)
            max_next_q = max([self.q_table[next_state][a] for a in valid_next_actions])
            target_q = reward + self.gamma * max_next_q
        
        self.q_table[state][action] = current_q + self.alpha * (target_q - current_q)
    
    def decay_epsilon(self):
        """Decrease exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save_model(self, filename="trained_q_model_fixed.pkl"):
        """Save Q-table to file."""
        with open(filename, 'wb') as f:
            pickle.dump({
                'q_table': dict(self.q_table),
                'epsilon': self.epsilon,
                'episode_rewards': self.episode_rewards,
                'episode_lengths': self.episode_lengths,
                'collisions': self.collisions,
                'successful_episodes': self.successful_episodes
            }, f)
        print(f"Model saved to {filename}")


def train_agent(num_episodes=300, max_steps=300, render=False):
    """
    Train Q-learning agent with proper SUMO collision handling.
    """
    agent = QLearningAgent(
        learning_rate=0.2,       # Higher for faster learning
        discount_factor=0.85,    # Focus on near-term rewards
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995
    )
    
    ego_id = "vehAgent"
    TRAINING_SPEED = 12.0  # m/s (~43 km/h) - FIXED SPEED FOR CONSISTENCY
    
    print(f"\n{'='*70}")
    print("Q-LEARNING TRAINING - FINAL VERSION")
    print(f"{'='*70}")
    print("KEY FIX: Proper collision detection in SUMO")
    print(f"  - Training speed: {TRAINING_SPEED} m/s (~{TRAINING_SPEED*3.6:.0f} km/h)")
    print(f"  - Detects 'stuck' states as collisions")
    print(f"  - Start position: 15m (safe distance)")
    print(f"  - Lane change time: 2.5s (responsive)")
    print(f"{'='*70}\n")
    
    for episode in range(num_episodes):
        sumo_cmd = [
            "sumo-gui" if render else "sumo",
            "-c", "data2/obstacles.sumocfg",
            "--collision.action", "warn",
            "--collision.mingap-factor", "0",  # Allow closer approach
            "--xml-validation", "never",
            "--start", "true",
            "--quit-on-end", "true",
            "--step-length", "0.5",
        ]
        
        if not render:
            sumo_cmd.extend(["--no-warnings", "true"])
        
        try:
            traci.start(sumo_cmd)
        except Exception as e:
            print(f"Error starting SUMO: {e}")
            continue
        
        # Start at 15m - good balance between safety and learning
        try:
            traci.vehicle.add(ego_id, "r_0", typeID="obstacle", 
                            depart=0, departLane=0, departPos=15.0)
            traci.vehicle.setSpeed(ego_id, TRAINING_SPEED)
            
            # CRITICAL: Disable SUMO's collision avoidance
            # 0 = disable all automatic safety features
            traci.vehicle.setSpeedMode(ego_id, 0)
            traci.vehicle.setLaneChangeMode(ego_id, 0)
        except traci.exceptions.TraCIException as e:
            print(f"Error adding vehicle: {e}")
            traci.close()
            continue
        
        episode_reward = 0
        step_count = 0
        collision_occurred = False
        success = False
        stuck_counter = 0  # Track how long vehicle is stuck
        
        traci.simulationStep()
        
        state = agent.get_state(ego_id)
        if state is None:
            traci.close()
            continue
        
        prev_position = 15.0
        prev_speed = TRAINING_SPEED
        
        # Episode loop
        for step in range(max_steps):
            # Keep all obstacles stationary
            all_vehicles = list(traci.vehicle.getIDList())
            for veh in all_vehicles:
                if veh != ego_id:
                    traci.vehicle.setLaneChangeMode(veh, 0)
                    traci.vehicle.setSpeed(veh, 0)
            
            # Get obstacle distance for reward calculation
            try:
                position = traci.vehicle.getLanePosition(ego_id)
                lane = traci.vehicle.getLaneIndex(ego_id)
                speed = traci.vehicle.getSpeed(ego_id)
                
                # Find nearest obstacle in current lane
                min_obstacle_dist = 1000
                for veh in all_vehicles:
                    if veh != ego_id:
                        try:
                            veh_lane = traci.vehicle.getLaneIndex(veh)
                            veh_pos = traci.vehicle.getLanePosition(veh)
                            if veh_lane == lane:
                                dist = veh_pos - position
                                if dist > 0:
                                    min_obstacle_dist = min(min_obstacle_dist, dist)
                        except:
                            pass
            except:
                collision_occurred = True
                break
            
            # Check if stuck (not moving for too long)
            if speed < 1.0:
                stuck_counter += 1
                if stuck_counter > 10:  # Stuck for 5 seconds
                    collision_occurred = True
                    break
            else:
                stuck_counter = 0
            
            # Choose and execute action
            action = agent.choose_action(state)
            agent.execute_action(ego_id, action)
            
            # Simulation step
            try:
                traci.simulationStep()
            except traci.exceptions.TraCIException:
                collision_occurred = True
                break
            
            step_count += 1
            
            # Get new state and reward
            next_state = agent.get_state(ego_id)
            
            if next_state is None:
                collision_occurred = True
                reward = -200
                done = True
            else:
                try:
                    reward, done = agent.calculate_reward(
                        ego_id, action, prev_position, state,
                        min_obstacle_dist, prev_speed
                    )
                    
                    current_position = traci.vehicle.getLanePosition(ego_id)
                    
                    if current_position > 1000:
                        success = True
                    
                    if done and not success:
                        collision_occurred = True
                    
                    prev_position = current_position
                    prev_speed = speed
                    
                except traci.exceptions.TraCIException:
                    collision_occurred = True
                    reward = -200
                    done = True
                    next_state = None
            
            # Update Q-table
            agent.update_q_value(state, action, reward, next_state, done)
            
            if next_state is not None:
                state = next_state
            episode_reward += reward
            
            # Timeout check
            if traci.simulation.getTime() > 120:
                done = True
            
            if done:
                break
        
        traci.close()
        agent.decay_epsilon()
        
        # Store metrics
        agent.episode_rewards.append(episode_reward)
        agent.episode_lengths.append(step_count)
        agent.collisions.append(1 if collision_occurred else 0)
        agent.successful_episodes.append(1 if success else 0)
        
        # Print progress every 15 episodes
        if (episode + 1) % 15 == 0:
            avg_reward = np.mean(agent.episode_rewards[-15:])
            avg_length = np.mean(agent.episode_lengths[-15:])
            collision_rate = np.mean(agent.collisions[-15:])
            success_rate = np.mean(agent.successful_episodes[-15:])
            print(f"Episode {episode + 1}/{num_episodes}")
            print(f"  Avg Reward: {avg_reward:.2f}")
            print(f"  Avg Length: {avg_length:.2f}")
            print(f"  Collision Rate: {collision_rate:.1%}")
            print(f"  Success Rate: {success_rate:.1%}")
            print(f"  Epsilon: {agent.epsilon:.3f}")
            print(f"  Q-table: {len(agent.q_table)} states")
            print()
    
    agent.save_model("trained_q_model_fixed.pkl")
    plot_training_results(agent)
    
    return agent


def plot_training_results(agent):
    """Visualize training progress."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('Q-Learning Training Results - Final Version', 
                 fontsize=16, fontweight='bold')
    
    # Reward over episodes
    axes[0, 0].plot(agent.episode_rewards, alpha=0.6, linewidth=0.8)
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Total Reward')
    axes[0, 0].set_title('Reward per Episode')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
    
    # Moving average reward
    window = 20
    if len(agent.episode_rewards) >= window:
        moving_avg = np.convolve(agent.episode_rewards, 
                                 np.ones(window)/window, mode='valid')
        axes[0, 1].plot(moving_avg, linewidth=2)
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel(f'Avg Reward (window={window})')
        axes[0, 1].set_title('Moving Average Reward')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        axes[0, 1].axhline(y=100, color='g', linestyle='--', alpha=0.3, label='Good')
        axes[0, 1].legend()
    
    # Episode length
    axes[0, 2].plot(agent.episode_lengths, alpha=0.6, linewidth=0.8)
    axes[0, 2].set_xlabel('Episode')
    axes[0, 2].set_ylabel('Steps')
    axes[0, 2].set_title('Episode Length (Higher = Better)')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Collision rate
    if len(agent.collisions) >= window:
        collision_rate = np.convolve(agent.collisions, 
                                     np.ones(window)/window, mode='valid')
        axes[1, 0].plot(collision_rate, linewidth=2, color='red')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Collision Rate')
        axes[1, 0].set_title(f'Collision Rate (window={window})')
        axes[1, 0].set_ylim([0, 1.05])
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].axhline(y=0.3, color='orange', linestyle='--', 
                           alpha=0.5, label='Target: <30%')
        axes[1, 0].legend()
    
    # Success rate
    if len(agent.successful_episodes) >= window:
        success_rate = np.convolve(agent.successful_episodes,
                                   np.ones(window)/window, mode='valid')
        axes[1, 1].plot(success_rate, color='green', linewidth=2)
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Success Rate')
        axes[1, 1].set_title(f'Success Rate (window={window})')
        axes[1, 1].set_ylim([0, 1.05])
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].axhline(y=0.5, color='orange', linestyle='--', 
                          alpha=0.5, label='Target: >50%')
        axes[1, 1].legend()
    
    # Q-table size growth
    q_sizes = [len(agent.q_table)] * len(agent.episode_rewards)
    axes[1, 2].plot(range(1, len(agent.episode_rewards)+1), q_sizes, linewidth=2)
    axes[1, 2].set_xlabel('Episode')
    axes[1, 2].set_ylabel('States Visited')
    axes[1, 2].set_title('Q-Table Size Growth')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_results_fixed.png', dpi=150)
    print("\nTraining results saved to training_results_fixed.png")
    plt.show()


if __name__ == "__main__":
    print("\n" + "="*70)
    print("Q-LEARNING TRAINING - FINAL FIXED VERSION")
    print("="*70)
    print("\nCRITICAL FIX APPLIED:")
    print("  SUMO collision prevention addressed")
    print("  Detects 'stuck' vehicles as collisions")
    print("  Consistent training speed (12 m/s)")
    print("  Improved reward structure")
    print("  Better starting position (15m)")
    print("\nExpected results:")
    print("  Collision rate drops below 40%")
    print("  Success rate exceeds 40%")
    print("  Positive rewards after ~100 episodes")
    print("="*70 + "\n")
    
    choice = input("Start training? (y/n): ").strip().lower()
    if choice != 'y':
        print("Training cancelled.")
        exit()
    
    print("\nStarting training (this will take ~25 minutes)...\n")
    
    trained_agent = train_agent(
        num_episodes=300,
        max_steps=300,
        render=False
    )
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"Episodes: {len(trained_agent.episode_rewards)}")
    print(f"Final Collision Rate: {np.mean(trained_agent.collisions[-20:]):.1%}")
    print(f"Final Success Rate: {np.mean(trained_agent.successful_episodes[-20:]):.1%}")
    print(f"Q-table Size: {len(trained_agent.q_table)} states")
    print(f"\nModel saved to: trained_q_model_fixed.pkl")
    print("\nNext step: Test your model at SAME SPEED (12 m/s)")
    print("  python test_agent.py")
    print("  Choose custom mode, set speed to 12.0 m/s")
    print("="*70 + "\n")