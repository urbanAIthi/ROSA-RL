import sys
import logging
import configparser
import numpy as np
from os.path import dirname, abspath
from collections import deque
from typing import List, Dict

# Add the root directory of the project to sys.path
root_dir = dirname(dirname(abspath(__file__)))  # Adjust the number of dirname calls to get to the project root
if root_dir not in sys.path:
    sys.path.append(root_dir)

from utils.helpers import configure_sumo
from utils.helpers import ensure_traci_closed


class VehicleObserver:
    """
    Class to get the state and rewards from the environment/ego vehicle.

    Args:
        config (configparser.ConfigParser): Configuration parser object with simulation settings.
        logger (logging.Logger): Logger instance for tracking experiment progress and issues.
        occupancy_data (dict): Occupancy status (ground-truth and prediction) per time step used to model occupancy via traffic lights.
    """

    def __init__(self, config: configparser.ConfigParser, logger: logging.Logger, evaluate: bool, sumo_path: str, occupancy_data: dict, vehicle_id: str = 'ego') -> None:

        self.config = config
        self.logger = logger
        self.evaluate = evaluate
        self.sumo_path = sumo_path
        self.occupancy_data = occupancy_data
        self.vehicle_id = vehicle_id

        self.sumo_cfg = config.get('Simulation', 'sumo_cfg')
        self.base = self.config.getint('Simulation', 'base_starttime')
        self.seed = self.config.get('Simulation', 'seed')
        self.max_speed = self.config.getfloat('General', 'max_speed')
        self.ground_truth = self.config.getboolean('Prediction', 'ground_truth')
        self.threshold = 0.5

        self.rewards = list()  # Stores the reward values in one environment step
        self.states = list()  # Stores the state values in one environment step
        self.action_deque = deque([1 for _ in range(5)], maxlen=5)
        self.state = None

        # Initialize the reward storages to keep track of the individual rewards
        self.reward_waiting = list()
        self.reward_traveltime = list()
        self.reward_keep_action = list()

        if self.config.getboolean('Simulation', 'libsumo'):
            import libsumo as traci
        else:
            import traci
        self.traci = traci


    def return_reward(self) -> float:
        """
        Aggregation of the rewards.
        """
        reward = sum(r for r in self.rewards if
                     r is not None)
        self.rewards = list()
        return reward

    def return_state(self) -> List[float]:
        """
        Aggregation of the states.
        """
        state = self.states[-1]
        return state

    def reset_reward(self) -> None:
        """
        Reset of rewards.
        """
        self.rewards = list()

    def reset_state(self) -> None:
        """
        Reset of states.
        """
        self.states = list()

    def get_reward(self) -> float:
        """
        Get the current reward of the time step.
        """
        reward = 0.0

        if self.vehicle_id in self.traci.vehicle.getIDList():

            current_speed = self.traci.vehicle.getSpeed(self.vehicle_id)
            road_id = self.traci.vehicle.getRoadID(self.vehicle_id)

            if road_id == 'E0':

                # Action smoothness
                if self.config.getboolean('RL-Reward', 'keep_action'):
                    if len(self.action_deque) > 1:
                        delta_action = abs(float(self.action_deque[-1]) - float(self.action_deque[-2]))
                        reward_value = -delta_action * self.config.getfloat('RL-Reward', 'keep_action_factor')
                        reward += reward_value
                        self.reward_keep_action.append(reward_value)

                # Travel time
                # Small per step penalty
                if self.config.getboolean('RL-Reward', 'step_punishment'):
                    reward_value = -self.config.getfloat('RL-Reward', 'step_punishment_factor')  # tiny step cost
                    reward += reward_value
                    self.reward_traveltime.append(reward_value)

                # Waiting time and stops
                if self.config.getboolean('RL-Reward', 'waiting'):
                    if current_speed < 2:
                        reward_value = -self.config.getfloat('RL-Reward', 'waiting_factor')
                    else:
                        reward_value = 0
                    reward += reward_value
                    self.reward_waiting.append(reward_value)

            else:  # in roundabout
                reward += (current_speed / self.max_speed)
                reward_value = -self.config.getfloat('RL-Reward', 'step_punishment_factor')  # tiny step cost
                reward += reward_value

        return float(reward)


    def get_state(self) -> np.ndarray:
        """
        Chooses the state function to robtain the RL observation (either uncertainty-aware or not).

        Returns:
             obs (np.ndarray): RL Observation.
        """

        if self.config.getboolean('RL-State', 'uncertainty_aware') == True:
            obs = self.get_state_UA()
        else:
            obs = self.get_state_conv()

        return obs

    
    def get_state_UA(self) -> np.ndarray:
        """
        Gets the uncertainty-aware RL observation for the current SUMO step.

        Returns:
            obs (np.ndarray): RL observation.
                obs[0]: Ego vehicle speed.
                obs[1]: Ego vehicle distance to the stop line.
                obs[2]: Time-to-arrival of the ego-vehicle based on its current speed.
                obs[3]: Time-to-arrival of the ego-vehicle based on the maximum speed.
                obs[4]: Occupancy status at tta_current.
                obs[5]: Prediction confidence for occupancy status at tta_current.
                obs[6]: Binary flag for being in the prediction window.
                obs[7]: Occupancy status at tta_max.
                obs[8]: Prediction confidence for occupancy status at tta_max.
        """

        obs = np.zeros(9, dtype=float)

        if (self.config.get('General', 'agent') == 'MB'):
            pass
        else:
            timestep = self.traci.simulation.getTime() - self.base
            road_id = self.traci.vehicle.getRoadID(self.vehicle_id)
            current_speed = self.traci.vehicle.getSpeed(self.vehicle_id)

            pos_on_lane = self.traci.vehicle.getLanePosition(self.vehicle_id)
            current_distance = 150 - pos_on_lane
            self.logger.debug(f'Distance Entry: {current_distance}')

            if road_id == 'E0':

                obs[0] = round(current_speed, 2)
                obs[1] = round(max(0, current_distance), 2)

                # Time-to-arrival of the ego vehicle based on its current speed
                tta = round((current_distance / current_speed)) if current_speed > 1 else 0
                self.logger.debug(f'Time-to-arrival at stop line: {tta}')
                obs[2] = tta

                # Time-to-arrival of the ego vehicle based on the maximum speed
                tta_max = round((current_distance / self.max_speed))
                obs[3] = tta_max

                # Occupancy and confidence for tta_current
                if self.ground_truth:  # Ground-truth occupancy data
                    if tta > 5:  # Not in prediction window
                        obs[4] = 0
                        obs[5] = 0
                        obs[6] = 0
                    else:
                        obs[6] = 1  # Flag for being in prediction window
                        timestep_key = f"timestep_{int(timestep + tta)}"
                        entry = self.occupancy_data.get(timestep_key, None)
                        out = entry["input"] if entry is not None else 0
                        if out == 1:
                            obs[4] = 1
                            obs[5] = 1
                        else:
                            obs[4] = 0  # Should already be zero, lets just be sure
                            obs[5] = -1
                else:
                    if tta > 5:
                        obs[4] = 0
                        obs[5] = 0
                        obs[6] = 0
                    else:
                        obs[6] = 1  # Flag for being in prediction window
                        timestep_key = f"timestep_{int(timestep)}"
                        entry = self.occupancy_data.get(timestep_key, None)
                        if tta == 0:
                            out = entry[
                                "input"] if entry is not None else 0  # If currently at stop line, take current occupancy status
                            if out == 1:
                                obs[4] = 1
                                obs[5] = 1
                            else:
                                obs[4] = 0  # Should already be zero, lets just be sure
                                obs[5] = -1
                        else:
                            predictions = entry.get("predictions", {}) if entry is not None else {}
                            out = round(predictions.get(f"t+{tta}", 0), 2)
                            margin = out - self.threshold
                            margin_norm = margin / max(self.threshold, 1 - self.threshold, 1e-3)
                            out = 1 if out >= self.threshold else 0  # Binarized occupancy
                            obs[4] = float(out)
                            obs[5] = round(margin_norm, 2)

                # Occupancy and confidence for tta_max
                if self.ground_truth:
                    timestep_key_max = f"timestep_{int(timestep + tta_max)}"
                    entry_max = self.occupancy_data.get(timestep_key_max, None)
                    out_max = entry_max["input"] if entry_max is not None else 0
                    if out_max == 1:
                        obs[7] = 1
                        obs[8] = 1
                    else:
                        obs[7] = 0  # Should already be zero, lets just be sure
                        obs[8] = -1
                else:
                    timestep_key_max = f"timestep_{int(timestep)}"
                    entry_max = self.occupancy_data.get(timestep_key_max, None)
                    if tta == 0:
                        out_max = entry_max[
                            "input"] if entry_max is not None else 0  # If currently at stop line, take current occupancy status
                        if out_max == 1:
                            obs[7] = 1
                            obs[8] = 1
                        else:
                            obs[7] = 0  # Should already be zero, lets just be sure
                            obs[8] = -1
                    else:
                        predictions_max = entry_max.get("predictions", {}) if entry_max is not None else {}
                        out_max = round(predictions_max.get(f"t+{tta_max}", 0), 2)
                        margin_max = out_max - self.threshold
                        margin_norm_max = margin_max / max(self.threshold, 1 - self.threshold, 1e-3)
                        out_max = 1 if out_max >= self.threshold else 0  # Binarized occupancy
                        obs[7] = float(out_max)
                        obs[8] = round(margin_norm_max, 2)

            else:

                obs = np.full(9, -1.0, dtype=float)

        self.state = obs

        return obs


    def get_state_conv(self) -> np.ndarray:
        """
        Gets the RL observation for the current SUMO step without incorporating confidence measures.

        Returns:
            obs (np.ndarray): RL observation.
                obs[0]: Ego vehicle speed.
                obs[1]: Ego vehicle distance to the stop line.
                obs[2]: Time-to-arrival of the ego-vehicle based on its current speed.
                obs[3]: Time-to-arrival of the ego-vehicle based on the maximum speed.
                obs[4]: Occupancy status at tta_current.
                obs[5]: Binary flag for being in the prediction window.
                obs[6]: Occupancy status at tta_max.
        """

        obs = np.zeros(7, dtype=float)

        if (self.config.get('General', 'agent') == 'MB'):
            pass
        else:
            timestep = self.traci.simulation.getTime() - self.base
            road_id = self.traci.vehicle.getRoadID(self.vehicle_id)
            current_speed = self.traci.vehicle.getSpeed(self.vehicle_id)

            pos_on_lane = self.traci.vehicle.getLanePosition(self.vehicle_id)
            current_distance = 150 - pos_on_lane
            self.logger.debug(f'Distance Entry: {current_distance}')

            if road_id == 'E0':

                obs[0] = round(current_speed, 2)
                obs[1] = round(max(0, current_distance), 2)

                # Time-to-arrival of the ego vehicle based on its current speed
                tta = round((current_distance / current_speed)) if current_speed > 1 else 0
                self.logger.debug(f'Time-to-arrival at stop line: {tta}')
                obs[2] = tta

                # Time-to-arrival of the ego vehicle based on the maximum speed
                tta_max = round((current_distance / self.max_speed))
                obs[3] = tta_max

                # Occupancy for tta_current
                if self.ground_truth:  # Ground-truth occupancy data
                    if tta > 5:  # Not in prediction window
                        obs[4] = 0
                        obs[5] = 0
                    else:
                        obs[5] = 1  # Flag for being in prediction window
                        timestep_key = f"timestep_{int(timestep + tta)}"
                        entry = self.occupancy_data.get(timestep_key, None)
                        out = entry["input"] if entry is not None else 0
                        if out == 1:
                            obs[4] = 1
                        else:
                            obs[4] = 0  # Should already be zero, lets just be sure
                else:
                    if tta > 5:
                        obs[4] = 0
                        obs[5] = 0
                    else:
                        obs[5] = 1  # Flag for being in prediction window
                        timestep_key = f"timestep_{int(timestep)}"
                        entry = self.occupancy_data.get(timestep_key, None)
                        if tta == 0:
                            out = entry["input"] if entry is not None else 0
                            if out == 1:
                                obs[4] = 1
                            else:
                                obs[4] = 0  # Should already be zero, lets just be sure
                        else:
                            predictions = entry.get("predictions", {}) if entry is not None else {}
                            out = round(predictions.get(f"t+{tta}", 0), 2)
                            out = 1 if out >= self.threshold else 0  # Binarized occupancy
                            obs[4] = float(out)

                # Occupancy for tta_max
                if self.ground_truth:
                    timestep_key_max = f"timestep_{int(timestep + tta_max)}"
                    entry_max = self.occupancy_data.get(timestep_key_max, None)
                    out_max = entry_max["input"] if entry_max is not None else 0
                    if out_max == 1:
                        obs[6] = 1
                    else:
                        obs[6] = 0  # Should already be zero, lets just be sure
                else:
                    timestep_key_max = f"timestep_{int(timestep)}"
                    entry_max = self.occupancy_data.get(timestep_key_max, None)
                    if tta == 0:
                        out_max = entry_max["input"] if entry_max is not None else 0
                        if out_max == 1:
                            obs[6] = 1
                        else:
                            obs[6] = 0  # Should already be zero, lets just be sure
                    else:
                        predictions_max = entry_max.get("predictions", {}) if entry_max is not None else {}
                        out_max = round(predictions_max.get(f"t+{tta_max}", 0), 2)
                        out_max = 1 if out_max >= self.threshold else 0  # Binarized occupancy
                        obs[6] = float(out_max)

            else:

                obs = np.full(7, -1.0, dtype=float)

        self.state = obs

        return obs


    def get_state_dim(self) -> int:
        """
        Start the simulation to get the state dimension.
        """
        sumo_cmd = configure_sumo(False, self.sumo_path, self.sumo_cfg, self.base, self.seed)

        ensure_traci_closed()
        self.traci.start(sumo_cmd)
        while True:
            self.traci.simulation.step()
            ids = self.traci.vehicle.getIDList()
            if self.vehicle_id in ids:
                self.traci.simulation.step()
                break
        state = self.get_state()
        self.traci.close()
        return len(state)


if __name__ == '__main__':
    raise NotImplementedError("This script is not intended to be run directly.")
