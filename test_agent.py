"""
Separate testing file for trained Q-learning agent.
Run this after training to test your model multiple times.

Usage:
    python test_agent.py
"""

import traci
import numpy as np
import pickle
from collections import defaultdict
import time


class QLearningAgent:
    """Q-Learning agent - simplified version for testing only."""
    
    def __init__(self):
        self.q_table = defaultdict(lambda: np.zeros(3))
        self.epsilon = 0.0  # No exploration during testing
        self.actions = [0, 1, 2]
        self.action_names = ["KEEP_LANE", "CHANGE_LEFT", "CHANGE_RIGHT"]
    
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
                return 0
            elif dist < 25:
                return 1
            elif dist < 50:
                return 2
            elif dist < 100:
                return 3
            else:
                return 4
        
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
        """Choose best action (pure exploitation for testing)."""
        valid_actions = self.get_valid_actions(state)
        q_values = self.q_table[state]
        valid_q_values = [(action, q_values[action]) for action in valid_actions]
        action = max(valid_q_values, key=lambda x: x[1])[0]
        return action
    
    def execute_action(self, ego_id, action):
        """Execute action in SUMO."""
        try:
            current_lane = traci.vehicle.getLaneIndex(ego_id)
            
            if action == 0:
                pass  # Keep lane
            elif action == 1 and current_lane == 0:
                traci.vehicle.changeLane(ego_id, 1, 2.5)  # Match training: 2.5s
            elif action == 2 and current_lane == 1:
                traci.vehicle.changeLane(ego_id, 0, 2.5)  # Match training: 2.5s
        except traci.exceptions.TraCIException:
            pass
    
    def load_model(self, filename="trained_q_model_fixed.pkl"):
        """Load trained Q-table from file."""
        try:
            with open(filename, 'rb') as f:
                data = pickle.load(f)
                self.q_table = defaultdict(lambda: np.zeros(3), data['q_table'])
            print(f"✓ Model loaded successfully from {filename}")
            print(f"  Q-table has {len(self.q_table)} states")
            return True
        except FileNotFoundError:
            print(f"✗ Error: Model file '{filename}' not found!")
            print("  Please train the model first by running train_q2.py")
            return False
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            return False


def test_agent_visual(agent, num_episodes=5, vehicle_speed=12.0, gui_delay=150):
    """
    Test agent with VISIBLE simulation for watching behavior.
    
    IMPORTANT: vehicle_speed MUST match training speed!
    Default is 12.0 m/s (~43 km/h) to match training.
    
    Parameters:
    -----------
    agent: Trained QLearningAgent
    num_episodes: Number of test episodes to run
    vehicle_speed: Ego vehicle speed in m/s (12.0 = ~43 km/h, matches training)
    gui_delay: Milliseconds between steps (150 = ~6.7 steps/sec, watchable)
    """
    ego_id = "vehAgent"
    
    print("\n" + "="*70)
    print("VISUAL TESTING MODE - Watch the agent navigate!")
    print("="*70)
    print(f"Vehicle Speed: {vehicle_speed} m/s (~{vehicle_speed*3.6:.0f} km/h)")
    print(f"Simulation Speed: {1000/gui_delay:.1f} steps per second")
    print(f"Number of Episodes: {num_episodes}")
    print("⚠️  NOTE: Testing speed should match training speed!")
    print("   If trained at 12 m/s, test at 12 m/s for best results")
    print("="*70 + "\n")
    
    results = {
        'episodes': [],
        'rewards': [],
        'steps': [],
        'positions': [],
        'collisions': 0,
        'successes': 0
    }
    
    for episode in range(num_episodes):
        print(f"\n{'='*70}")
        print(f"Testing Episode {episode + 1}/{num_episodes}")
        print('='*70)
        
        # Start SUMO with GUI and slow speed
        sumo_cmd = [
            "sumo-gui",
            "-c", "data2/obstacles.sumocfg",
            "--collision.action", "warn",
            "--xml-validation", "never",
            "--start", "true",
            "--quit-on-end", "true",
            "--step-length", "0.1",  # Smaller steps = smoother animation
            "--delay", str(gui_delay),  # Slow down visualization
        ]
        
        try:
            traci.start(sumo_cmd)
        except Exception as e:
            print(f"Error starting SUMO: {e}")
            continue
        
        # Add ego vehicle with SLOW speed
        try:
            traci.vehicle.add(ego_id, "r_0", typeID="obstacle", 
                            depart=0, departLane=0, departPos=15.0)  # Match training position
            traci.vehicle.setSpeed(ego_id, vehicle_speed)  # Slow speed
            traci.vehicle.setLaneChangeMode(ego_id, 0)
            traci.vehicle.setSpeedMode(ego_id, 0)
            
            # Set vehicle color to make it stand out
            traci.vehicle.setColor(ego_id, (0, 255, 0, 255))  # Bright green
        except Exception as e:
            print(f"Error adding vehicle: {e}")
            traci.close()
            continue
        
        # Initial step
        traci.simulationStep()
        
        episode_reward = 0
        step_count = 0
        prev_position = 15.0  # Match start position
        collision = False
        success = False
        
        state = agent.get_state(ego_id)
        if state is None:
            traci.close()
            continue
        
        print("\nStarting navigation...")
        print(f"{'Step':<6} {'Lane':<6} {'Action':<14} {'Position':<10} {'Nearest Obstacle':<18}")
        print("-" * 70)
        
        # Episode loop
        for step in range(400):  # Longer timeout for slow speed
            # Keep obstacles stationary
            all_vehicles = list(traci.vehicle.getIDList())
            for veh in all_vehicles:
                if veh != ego_id:
                    traci.vehicle.setLaneChangeMode(veh, 0)
                    traci.vehicle.setSpeed(veh, 0)
            
            # Get current info for display
            try:
                current_lane = traci.vehicle.getLaneIndex(ego_id)
                current_position = traci.vehicle.getLanePosition(ego_id)
            except:
                collision = True
                break
            
            # Agent chooses action
            action = agent.choose_action(state)
            
            # Find nearest obstacle for display
            min_obstacle_dist = 1000
            for veh in all_vehicles:
                if veh != ego_id:
                    try:
                        veh_pos = traci.vehicle.getLanePosition(veh)
                        dist = veh_pos - current_position
                        if dist > 0:
                            min_obstacle_dist = min(min_obstacle_dist, dist)
                    except:
                        pass
            
            # Print every 20 steps for readability
            if step % 20 == 0 or action != 0:  # Always show lane changes
                action_str = agent.action_names[action]
                if action != 0:
                    action_str = f"→ {action_str} ←"  # Highlight lane changes
                print(f"{step:<6} {current_lane:<6} {action_str:<14} "
                      f"{current_position:<10.1f} {min_obstacle_dist:<18.1f}")
            
            # Execute action
            agent.execute_action(ego_id, action)
            
            # Simulation step
            try:
                traci.simulationStep()
                step_count += 1
            except traci.exceptions.TraCIException:
                collision = True
                print("\n✗ Collision detected!")
                break
            
            # Get new state
            next_state = agent.get_state(ego_id)
            if next_state is None:
                collision = True
                print("\n✗ Vehicle lost!")
                break
            
            try:
                current_position = traci.vehicle.getLanePosition(ego_id)
                progress = current_position - prev_position
                episode_reward += progress * 0.5
                prev_position = current_position
            except:
                collision = True
                break
            
            # Check success
            if current_position > 1000:
                success = True
                episode_reward += 100
                print(f"\n✓ SUCCESS! Reached end of track at {current_position:.1f}m")
                break
            
            # Check timeout
            if traci.simulation.getTime() > 200:
                print(f"\n⏱ Timeout reached at {current_position:.1f}m")
                break
            
            state = next_state
        
        # Episode summary
        traci.close()
        
        print("\n" + "-" * 70)
        print("Episode Summary:")
        print(f"  Total Steps: {step_count}")
        print(f"  Final Position: {prev_position:.1f}m / 1061m")
        print(f"  Total Reward: {episode_reward:.2f}")
        
        if success:
            print(f"  Result: ✓ SUCCESS - Completed track!")
            results['successes'] += 1
        elif collision:
            print(f"  Result: ✗ COLLISION")
            results['collisions'] += 1
        else:
            print(f"  Result: ⏱ TIMEOUT - Progressed {prev_position:.0f}m")
        
        # Store results
        results['episodes'].append(episode + 1)
        results['rewards'].append(episode_reward)
        results['steps'].append(step_count)
        results['positions'].append(prev_position)
        
        # Pause between episodes
        if episode < num_episodes - 1:
            print(f"\nStarting next episode in 3 seconds...")
            time.sleep(3)
    
    # Final summary
    print("\n" + "="*70)
    print("FINAL TEST RESULTS")
    print("="*70)
    print(f"Episodes Tested: {num_episodes}")
    print(f"Successes: {results['successes']} ({results['successes']/num_episodes*100:.1f}%)")
    print(f"Collisions: {results['collisions']} ({results['collisions']/num_episodes*100:.1f}%)")
    print(f"Average Position: {np.mean(results['positions']):.1f}m")
    print(f"Average Steps: {np.mean(results['steps']):.1f}")
    print(f"Average Reward: {np.mean(results['rewards']):.2f}")
    print("="*70 + "\n")
    
    return results


def test_agent_fast(agent, num_episodes=20):
    """
    Fast testing without GUI for performance metrics.
    Use this to test many episodes quickly.
    """
    ego_id = "vehAgent"
    
    print("\n" + "="*70)
    print("FAST TESTING MODE - Performance Metrics")
    print("="*70)
    print(f"Running {num_episodes} episodes without GUI...")
    print("="*70 + "\n")
    
    results = {
        'successes': 0,
        'collisions': 0,
        'positions': [],
        'rewards': []
    }
    
    for episode in range(num_episodes):
        # Fast SUMO without GUI
        sumo_cmd = [
            "sumo",
            "-c", "data2/obstacles.sumocfg",
            "--collision.action", "warn",
            "--xml-validation", "never",
            "--start", "true",
            "--quit-on-end", "true",
            "--step-length", "0.5",
            "--no-warnings", "true"
        ]
        
        try:
            traci.start(sumo_cmd)
            traci.vehicle.add(ego_id, "r_0", typeID="obstacle", 
                            depart=0, departLane=0, departPos=15.0)  # Match training
            traci.vehicle.setSpeed(ego_id, 12.0)  # Match training speed!
            traci.vehicle.setLaneChangeMode(ego_id, 0)
            traci.vehicle.setSpeedMode(ego_id, 0)
            
            traci.simulationStep()
            
            episode_reward = 0
            prev_position = 15.0  # Match start position
            collision = False
            success = False
            
            state = agent.get_state(ego_id)
            
            for step in range(250):
                all_vehicles = list(traci.vehicle.getIDList())
                for veh in all_vehicles:
                    if veh != ego_id:
                        traci.vehicle.setLaneChangeMode(veh, 0)
                        traci.vehicle.setSpeed(veh, 0)
                
                action = agent.choose_action(state)
                agent.execute_action(ego_id, action)
                
                try:
                    traci.simulationStep()
                    next_state = agent.get_state(ego_id)
                    current_position = traci.vehicle.getLanePosition(ego_id)
                    
                    episode_reward += (current_position - prev_position) * 0.5
                    prev_position = current_position
                    
                    if current_position > 1000:
                        success = True
                        episode_reward += 100
                        break
                    
                    if traci.simulation.getTime() > 150:
                        break
                    
                    state = next_state
                except:
                    collision = True
                    break
            
            traci.close()
            
            # Store results
            results['positions'].append(prev_position)
            results['rewards'].append(episode_reward)
            if success:
                results['successes'] += 1
            elif collision:
                results['collisions'] += 1
            
            # Progress indicator
            if (episode + 1) % 5 == 0:
                print(f"Completed {episode + 1}/{num_episodes} episodes...")
        
        except Exception as e:
            print(f"Error in episode {episode + 1}: {e}")
            try:
                traci.close()
            except:
                pass
            continue
    
    # Print results
    print("\n" + "="*70)
    print("FAST TEST RESULTS")
    print("="*70)
    print(f"Episodes Tested: {num_episodes}")
    print(f"Successes: {results['successes']} ({results['successes']/num_episodes*100:.1f}%)")
    print(f"Collisions: {results['collisions']} ({results['collisions']/num_episodes*100:.1f}%)")
    print(f"Timeouts: {num_episodes - results['successes'] - results['collisions']}")
    print(f"Average Position: {np.mean(results['positions']):.1f}m")
    print(f"Average Reward: {np.mean(results['rewards']):.2f}")
    print(f"Best Position: {max(results['positions']):.1f}m")
    print("="*70 + "\n")
    
    return results


def main():
    """Main testing interface with options."""
    print("\n" + "="*70)
    print("Q-LEARNING AGENT TESTING")
    print("="*70)
    
    # Ask which model to load
    print("\nAvailable models:")
    print("  1. trained_q_model_fixed.pkl (default)")
    print("  2. q_model_improved.pkl (if you trained with improved version)")
    print("  3. Custom filename")
    
    try:
        model_choice = input("\nWhich model? (1-3, default=1): ").strip()
    except KeyboardInterrupt:
        print("\n\nExiting...")
        return
    
    if model_choice == "2":
        model_file = "q_model_improved.pkl"
    elif model_choice == "3":
        model_file = input("Enter model filename: ").strip()
    else:
        model_file = "trained_q_model_fixed.pkl"
    
    # Load trained agent
    agent = QLearningAgent()
    if not agent.load_model(model_file):
        print("\nExiting...")
        return
    
    print("\nSelect testing mode:")
    print("  1. Visual Mode (SLOW, with GUI - watch behavior)")
    print("  2. Fast Mode (NO GUI - performance metrics)")
    print("  3. Custom Visual Mode (adjust speed)")
    
    try:
        choice = input("\nEnter choice (1-3): ").strip()
    except KeyboardInterrupt:
        print("\n\nExiting...")
        return
    
    if choice == "1":
        # Default visual mode: matches training speed
        test_agent_visual(
            agent, 
            num_episodes=3,
            vehicle_speed=12.0,     # ~43 km/h - matches training
            gui_delay=150            # ~6.7 fps - still watchable
        )
    
    elif choice == "2":
        # Fast mode for metrics
        try:
            num_ep = input("Number of episodes (default 20): ").strip()
            num_ep = int(num_ep) if num_ep else 20
        except:
            num_ep = 20
        
        test_agent_fast(agent, num_episodes=num_ep)
    
    elif choice == "3":
        # Custom visual settings
        print("\nCustom Visual Settings:")
        
        try:
            num_ep = input("  Number of episodes (default 3): ").strip()
            num_ep = int(num_ep) if num_ep else 3
            
            speed = input("  Vehicle speed in m/s (default 12.0, ~43 km/h): ").strip()
            speed = float(speed) if speed else 12.0
            
            delay = input("  GUI delay in ms (default 200, slower = higher): ").strip()
            delay = int(delay) if delay else 200
            
            test_agent_visual(
                agent,
                num_episodes=num_ep,
                vehicle_speed=speed,
                gui_delay=delay
            )
        except ValueError:
            print("Invalid input! Using defaults...")
            test_agent_visual(agent, num_episodes=3, vehicle_speed=12.0, gui_delay=150)
    
    else:
        print("Invalid choice! Exiting...")
    
    print("\nTesting complete! Run this script again anytime to test more.\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTesting interrupted by user.")
        try:
            traci.close()
        except:
            pass