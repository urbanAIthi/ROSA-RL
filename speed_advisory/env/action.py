import configparser
import logging
import numpy as np
import json

def map_values(original_value: float, new_min: float, new_max: float, original_min: float = -1, original_max: float = 1) -> float:
    """
    This function maps the values of the action space to the values of the speed range.

    Args:
        original_value (float): Value to be mapped.
        new_min (float): Minimum of the speed range.
        new_max (float): Maximum of the speed range.
        original_min (float): Minimium of the original value.
        original_max (float): Maximum of the original value.

    Returns:
        mapped_value (float): Speed advisory. 
    """

    if isinstance(original_value, (list, tuple, np.ndarray)):
        original_value = float(original_value[0])
    mapped_value = ((original_value - original_min) / (original_max - original_min)) * (new_max - new_min) + new_min

    return mapped_value


class ActionDefinition():
    """
    Defines the behavior and action execution for a simulated vehicle agent
    based on configuration parameters and prediction data.
    This class executes vehicle actions and traffic light control during simulation. The traffic lights represent the predicted occupany status at the roundabout, red for occupied and green for free.

    Args:
        config (configparser.ConfigParser): Configuration parser object with simulation settings.
        logger (logging.Logger): Logger instance for tracking experiment progress and issues.
        occupancy_data (dict): Occupancy status (ground-truth and prediction) per time step used to model occupancy via traffic lights.
    """

    def __init__(self, config: configparser.ConfigParser, logger: logging.Logger, occupancy_data: dict) -> None:

        self.config = config
        self.logger = logger

        self.base = self.config.getint('Simulation', 'base_starttime')
        self.agent = self.config.get('General', 'agent')
        self.max_speed = self.config.getfloat('General', 'max_speed')
        self.min_speed = self.config.getfloat('General', 'min_speed')
        self.max_deceleration = self.config.getfloat('General', 'max_deceleration')
        self.max_acceleration = self.config.getfloat('General', 'max_acceleration')

        # Choose SUMO interface: libsumo or traci
        if self.config.getboolean('Simulation', 'libsumo'):
            import libsumo as traci
        else:
            import traci
        self.traci = traci

        self.occupancy_data = occupancy_data


    def set_action(self, action: float, vehicle_id: str, pre_eval, training_active=False) -> None:
        """
        Sets the action of the ego vehicle.

        Args:
            action (float): Action to be executed.
            vehicle_id (str): Identifier of the vehicle to control.
            pre_eval (bool): Flag indicating if the simulation is in the pre-evaluation phase without ROSA.
            training_active (bool): Flag indicating if the vehicle agent is within the training window (time-to-arrival below 5s).
        """

        # Model occupancy via traffic light
        self.model_occupancy()

        # If in pre-evaluation phase, only set default vehicle dynamics
        if pre_eval:
            self.set_pre_eval(vehicle_id)
            return

        self.set_speed(action, vehicle_id)


    def model_occupancy(self):
        """
        Controls the traffic light states based on predicted occupancy.
        """

        timestep = self.traci.simulation.getTime() - self.base
        timestep_key = f"timestep_{int(timestep)}"

        # Get occupancy data for current time step
        entry = self.occupancy_data.get(timestep_key, None)
        if entry is None:
            print(f"No data for timestep {timestep}")
            occupancy = 0
        else:
            occupancy = entry["input"]

        # Model occupancy via traffic light
        tl_id = 'J1'
        self.traci.trafficlight.setProgram(tl_id, "0")
        self.traci.trafficlight.setRedYellowGreenState(tl_id, 'G')  # default to green

        # Occupied == red
        if occupancy == 1:
            self.traci.trafficlight.setRedYellowGreenState(tl_id, 'r')
        else:
            self.traci.trafficlight.setRedYellowGreenState(tl_id, 'G')


    def set_pre_eval(self, vehicle_id: str) -> None:
        """
        Sets the vehicle dynamic parameters during the pre evaluation phase to be comparable in the evaluation.

         Args:
            vehicle_id (str): Identifier of the vehicle to control.
        """

        # Set the max and min deceleration of the ego vehicle according to the configuration
        self.traci.vehicle.setDecel(vehicle_id, self.max_deceleration)
        self.traci.vehicle.setAccel(vehicle_id, self.max_acceleration)
        self.traci.vehicle.setMaxSpeed(vehicle_id, self.max_speed)
        self.traci.vehicle.setEmergencyDecel(vehicle_id, 5)

        # Set max speed for pre_eval
        self.traci.vehicle.setSpeed(vehicle_id, self.max_speed)


    def set_speed(self, action: float, vehicle_id: str) -> None:
        """
        This function sets the speed of the ego vehicle according to the action definition.

         Args:
            action (float): Action to be executed.
            vehicle_id (str): Identifier of the vehicle to control.
        """

        # Set the max and min deceleration of the ego vehicle according to the configuration
        self.traci.vehicle.setDecel(vehicle_id, self.max_deceleration)
        self.traci.vehicle.setAccel(vehicle_id, self.max_acceleration)
        self.traci.vehicle.setMaxSpeed(vehicle_id, self.max_speed)
        self.traci.vehicle.setEmergencyDecel(vehicle_id, 5)

        # Execute the ROSA action
        if self.config.get('General', 'agent') == 'MB':
            self.traci.vehicle.setSpeed(vehicle_id, action)

        elif self.config.get('General', 'agent') == 'RL':
            # Map the actions to the speed range
            speed = map_values(action, self.min_speed, self.max_speed)
            self.traci.vehicle.setSpeed(vehicle_id, float(speed))

        self.logger.debug(f'++++++++++++++++++++++ action {action}')


if __name__ == "__main__":
    raise NotImplementedError("This script is not intended to be run directly.")