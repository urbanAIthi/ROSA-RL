import os
import configparser
import logging
import numpy as np
import xml.etree.ElementTree as ET
from typing import Tuple, List
from gymnasium import Env
from gymnasium.spaces import Box

from env.observation import VehicleObserver
from env.action import ActionDefinition
from env.emissions import bev, ice
from utils.helpers import configure_sumo
from env.rl_scenarios import ScenarioSampler


class SumoEnv(Env):
    """
    Initializes the SUMO simulation environment.
    Inherits from gym.Env and implements required env interface methods.

    Args:
        config (configparser.ConfigParser): Configuration parser object with simulation settings.
        logger (logging.Logger): Logger instance for tracking experiment progress and issues.
        sumo_path (str): Path to the SUMO configuration files.
        evaluate (bool): If True, the environment is used in evaluation mode.
        evaluator: Evaluation object used to log performance (only relevant in evaluation mode).
        gui (bool): If True, the SUMO GUI is displayed. Defaults to False.
        ad (int): Offset time to the base time for the ego vehicle to start in the simulation (only relevant in evaluation mode).
    """
    def __init__(
        self,
        config: configparser.ConfigParser,
        logger: logging.Logger,
        sumo_path: str,
        occupancy_data: dict,
        evaluate: bool = False,
        evaluator=None,
        gui: bool = False,
        ad: int = 0,
    ) -> None:

        super().__init__()

        self.config = config
        self.logger = logger
        self.sumo_path = sumo_path
        self.occupancy_data = occupancy_data
        self.evaluate = evaluate
        self.evaluator = evaluator
        self.gui = gui or self.config.getboolean('Simulation', 'gui')

        if evaluate:
            self.ad = ad
        else:
            self.sampler = ScenarioSampler()
            self.ad = self.sampler.sample_scenarios()


        self.base = self.config.getint('Simulation', 'base_starttime')
        self.sumo_cfg = self.config.get('Simulation', 'sumo_cfg')
        self.max_speed = config.getfloat('General', 'max_speed')
        self.vehicle_id = 'ego'
        self.emission_class = self.config.get('Simulation', 'vehicle_type')
        self.seed = self.config.get('Simulation', 'seed')

        # Choose SUMO interface: libsumo or traci
        if self.config.getboolean('Simulation', 'libsumo'):
            import libsumo as traci
        else:
            import traci
        self.traci = traci

        # Define the action space (agent outputs values between -1 and 1 )
        self.action_definition = ActionDefinition(self.config, self.logger, occupancy_data)
        # Define the simulation setup
        self._configure_simulation()

        self.training_active = False
        self.episode_step = 0
        self.pre_episode_step = 0
        self.training_passed = False

        # Default action
        if self.config.get('General', 'agent') == 'MB':
            self.default_action = self.max_speed
        elif self.config.get('General', 'agent') == 'RL':
            self.default_action = 1


    def step(self, action: int, pre_eval: bool = False) -> Tuple[List[float], float, bool, dict]:
        """
        Executes one step in the SUMO simulation using the given action. The simulation is stepped
        forward for a configured number of steps or until the ego vehicle is no longer present.
        If evaluation mode is active, performance metrics are gathered using the evaluator object.

        Args:
            action (int): Discrete action to be applied to the ego vehicle.
            pre_eval (bool): If True, performs a pre-evaluation action setup (baseline without ROSA).

        Returns:
            bool: True if the simulation is done (e.g., ego vehicle is no longer in the simulation), False otherwise.
        """

        if isinstance(action, (list, tuple, np.ndarray)):
            action = float(action[0])

        while True:
            done = False

            # Check if the ego vehicle is currently in the simulation
            if self.vehicle_id in self.traci.vehicle.getIDList():
                road_id = self.traci.vehicle.getRoadID(self.vehicle_id)

                # Advance the simulation until ego in prediction window
                while not self.training_active:
                    current_speed = self.traci.vehicle.getSpeed(self.vehicle_id)

                    if (road_id == 'E0'):
                        if (abs(current_speed) > 0.01):
                            pos_on_lane = self.traci.vehicle.getLanePosition(self.vehicle_id)
                            current_distance = 150 - pos_on_lane
                            self.logger.debug(f'Distance Entry: {current_distance}')
                            tta = round(current_distance / current_speed)
                        else:
                            tta = 0
                    else:
                        tta = -1

                    if tta <= 6:
                        self.training_active = True

                    self.state = None

                    # Set default action (max speed)
                    self.observer.action_deque.append(float(self.default_action))
                    self.action_definition.set_action(self.default_action, self.vehicle_id, pre_eval, self.training_active)
                    if self.training_active:
                        pass
                    else:
                        self.traci.simulation.step()
                    self.pre_episode_step +=1

                # Within the training and prediction window
                # Update the GUI to track the ego vehicle (optional)
                if self.gui:
                    pass
                    self.traci.gui.trackVehicle('View #0', self.vehicle_id)
                    self.traci.gui.setZoom('View #0', 100)

                # Apply the action to the ego vehicle
                if self.episode_step == 0 or road_id == 'E1':
                    self.observer.action_deque.append(float(self.default_action))
                    self.action_definition.set_action(self.default_action, self.vehicle_id, pre_eval, self.training_active)
                else:
                    self.action_definition.set_action(action, self.vehicle_id, pre_eval, self.training_active)
                    self.observer.action_deque.append(float(action))

                # Advance the simulaiton
                self.traci.simulation.step()

                if not 'ego' in self.traci.vehicle.getIDList():
                    done = True
                    self.state = self.observer.return_state()
                    self.observer.rewards.append(self.observer.get_reward())
                    self.reward = self.observer.rewards[-1]
                    break

                # Get states and rewards for RL agent
                self.state = self.observer.get_state()
                self.observer.states.append(self.state)
                self.reward = self.observer.get_reward()
                self.observer.rewards.append(self.reward)

                if self.config.get('General', 'agent') == 'MB':
                    self.state = self.occupancy_data
                elif self.config.get('General', 'agent') == 'RL':
                    self.state = self.observer.return_state()

                self.episode_step += 1

                # If in evaluation mode, collect evaluation data
                if self.evaluate & (self.vehicle_id in self.traci.vehicle.getIDList()):
                    self.evaluator.get_info(self.ad, self.occupancy_data, self.pre_episode_step)

                break # Exit the outer while-loop once the step loop has run

            else:
                # Advance the simulation until the ego vehicle appears
                self.traci.simulation.step()

        # Close the SUMO connection if simulation is done
        if done:
            self.traci.close()
        
        truncated = False

        return self.state, self.reward, done, truncated, {}

    def reset(self, **kwargs) -> np.ndarray:
        """
        Resets the SUMO environment for a new episode.
        """

        self.logger.debug('Resetting environment')
        # Generate ego vehicle and associated scenario
        self.generate_ego()
        # Prepare the SUMO startup command with current configuration
        self._sumo_cmd = configure_sumo(
            self.gui, self.sumo_path, self.sumo_cfg,
            self.ad + self.base - 180, self.seed)

        # Try starting the SUMO simulation, retrying if a connection issue occurs
        while True:
            try:
                self.traci.start(self._sumo_cmd)
                break  # Exit loop if TraCI connects successfully
            except self.traci.exceptions.TraCIException as e:
                # Log the error and attempt to close any potentially open connections
                self.logger.error(f'TraCIException encountered: {e}. Retrying...')
                self.traci.close()  # Ensure SUMO is closed before retrying

        # Initialize state as NumPy array
        self.state = np.zeros(self.num_states, dtype=np.float32)
        self.training_active = False

        self.observer.starttime = None

        info = {}

        return self.state, info


    def generate_ego(self) -> None:
        """
        Generates the ego vehicle with the specified route and departure time
        and inserts it into the SUMO route file.
        """

        # If not evaluating, pick a random departure time offset between 1 and 7200 seconds (evenly distributed across optimizable abd non-optimizable scenarios)
        if not self.evaluate:
            self.sampler = ScenarioSampler()
            self.ad = self.sampler.sample_scenarios()
        self.logger.debug(f'******************************** generating ego at {self.base + self.ad}')

        # Configure traffic setting
        route_file = self.config.get('Simulation', 'route_file')
        # Parse the route XML file
        tree = ET.parse(os.path.join(self.sumo_path, route_file))
        root = tree.getroot()

        # Validate emission class is either 'bev' or 'ice'
        assert self.emission_class in ['bev', 'ice'], 'Emission class must be either bev or ice'

        # Insert the new vehicle type XML snippet based on emission class
        if self.emission_class == 'bev':
            new_vtype = ET.fromstring(bev)
        else:
            new_vtype = ET.fromstring(ice)
        root.insert(0, new_vtype)

        # Create the ego vehicle element
        vehicle = ET.Element("vehicle", type='ego', id=self.vehicle_id, departSpeed="max", depart=str(self.ad + self.base), color="0,1,0")

        # Create and append the route element to the vehicle
        route = ET.Element("route", edges=self.config.get('Simulation', 'ego_route'))
        vehicle.append(route)

        # Alle Verkehrsteilnehmer (vehicles und persons) in einer Liste speichern
        traffic_elements = [elem for elem in root if elem.tag in ['vehicle']]

        # Insert the ego vehicle into the route file in order of departure time
        insert_index = len(root)
        ego_depart = self.base + self.ad
        for i, elem in enumerate(traffic_elements):
            depart_time = elem.attrib.get('depart')
            if depart_time is not None and float(depart_time) > ego_depart:
                insert_index = i
                break

        root.insert(insert_index, vehicle)

        # Write the updated route XML to a new file
        tree.write(os.path.join(self.sumo_path, "add_ego.rou.xml"))
        self.logger.debug('finished generating ego')


    def _configure_simulation(self) -> None:
        """
        Configures the simulation environment by performing essential setup steps:
        """
        self.generate_ego() # Generate the ego vehicle and inserts it into the simulation.
        self.steps = self._set_step_len() # Set the simulation step length from the configuration.
        self._setup_action_space() # Define the action space for the agent.
        self._setup_simulation_environment() # Set up and starts the SUMO simulation environment.

        self._setup_observer()
        self._setup_observation_space()


    def _set_step_len(self) -> int:
        """
        Retrieves the simulation step length from the configuration file.

        Returns:
            int: Number of steps to execute per action in the simulation.
        """
        step_len = self.config.getint('General', 'steps')
        return step_len

    def _setup_action_space(self) -> None:
        """
        Defines the action space for the agent.
        Here, the action space is a continuous Box space with one dimension, bounded between -1 and 1.
        """
        # Create a 1-dimensional continuous action space with bounds [-1, 1]
        self.action_space = Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)


    def _setup_simulation_environment(self) -> None:
        """
        Sets up the SUMO simulation environment.
        """
        self.steps = self.config.getint('General', 'steps')
        self.agent = self.config.get('General', 'agent')
        self.reward = 0
        # Compose the SUMO command with GUI flag, paths, scenario parameters, and random seed
        self._sumo_cmd = configure_sumo(self.gui, self.sumo_path, self.sumo_cfg, self.ad + self.base - 180, self.seed)
        # Start SUMO simulation with the generated command
        self.traci.start(self._sumo_cmd)


    def _setup_observer(self):
        """
        Sets up the vehicle observer to retrieve state and reward for the agent.
        """
        self.observer = VehicleObserver(self.config, self.logger, self.evaluate, self.sumo_path, self.occupancy_data)
        self.logger.debug('Finished setting up observer')
        self.num_states = self.observer.get_state_dim()
        self.logger.debug(f'Number of states: {self.num_states}')


    def _setup_observation_space(self):
        """
        Sets up the observtion space for the agent.
        """
        self.state = np.zeros(self.num_states, dtype=np.float32)
        self.observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.num_states,),
            dtype=np.float32
        )


if __name__ == "__main__":
    raise NotImplementedError("This script is not intended to be run directly.")