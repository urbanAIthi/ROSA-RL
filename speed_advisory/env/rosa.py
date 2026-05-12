import configparser
import logging


class ROSA_agent:
    """
    Calculates speed advisories (model-based) for the ego vehicle within the SUMO simulation.

    Args:
        config (configparser.ConfigParser): Configuration parser object with simulation settings.
        logger (logging.Logger): Logger instance for tracking experiment progress and issues.
    """

    def __init__(self, config: configparser.ConfigParser, logger: logging.Logger) -> None:

        self.config = config
        self.logger = logger

        self.vehicle_id = 'ego'
        self.max_speed = config.getfloat('General', 'max_speed')
        self.min_speed = config.getfloat('General', 'min_speed')
        self.base = self.config.getint('Simulation', 'base_starttime')

        self.ground_truth = config.getboolean('Prediction', 'ground_truth')
        self.model = config.get('Prediction', 'model')
        self.threshold = 0.5

        self.advisory_speed = self.max_speed
        self.advisories = []

        # Internal state to track whether advisory speeds have already been initialized
        self.advisory_speed_initialized = False
        self.stopping = False

        # Choose SUMO interface: libsumo or traci
        if self.config.getboolean('Simulation', 'libsumo'):
            import libsumo as traci
        else:
            import traci
        self.traci = traci


    def calculate_speedAdvisory(self, reaching_state: str, tta: int, distance: float) -> float:
        """
        Calculates the optimal advisory speed for a vehicle approaching a conflict zone.

        This function computes a recommended speed based on the current occupancy state
        the vehicle is expected to reach ("g" for free, "r" for occupied), the time until the vehicle
        would arrive at the stop line (tta), and the remaining distance. If the zone will be occupied
        upon arrival, the function calculates a reduced optimal speed.

        Args:
            reaching_state (str): Expected occupancy state when reaching the stop line ('g' or 'r').
            tta (int): Time (in seconds) until the vehicle reaches the stop line.
            distance (float): Distance (in meters) of the vehicle to the stop line.

        Returns:
            advisory_speed (float): Calculated advisory speed in m/s.
        """

        # Estimate time at which the ego vehicle should reach the stop line after applying ROSA (occupancy duration not known, therefore 1s later than without ROSA)
        new_arrival = tta+1

        # Determine advisory speed based on predicted occupancy state
        if reaching_state == "g":
            # If the vehicle reaches a free state, it can proceed at max speed
            advisory_speed = self.max_speed

        elif reaching_state == "r":
            # If the vehicle reaches an occupied zone, check if it can decelerate to hit the next free state
            if new_arrival > 0:
                ttg_speed = round(distance / new_arrival, 3) # Time-to-green speed

                # If this speed is within allowed bounds, use it; otherwise use min_speed
                if ttg_speed <= self.max_speed:
                    advisory_speed = max(ttg_speed, self.min_speed)
                else:
                    advisory_speed = self.max_speed
            else:
                # If new_arrival is invalid or negative, advise max speed to avoid delay
                advisory_speed = self.max_speed

        return advisory_speed

    def get_occupancy(self, step: int, occupancy_data: dict) -> int:
        """
        Obtains the occupancy (ground-truth and prediction) for the required time step.

        Args:
            step (int): Required occupancy time step.
            occupancy_data (dict): Occupancy status (ground-truth and prediction) per time step.

        Returns:
            occ (int): Binarized occupancy for the required time step.
        """

        # Get predictions for current time step
        timestep = self.traci.simulation.getTime() - self.base
        if self.ground_truth:  # Ground-truth occupancy data
            # Using input data
            timestep_key = f"timestep_{int(timestep + step)}"
            entry = occupancy_data.get(timestep_key, None)
            occ = entry["input"] if entry is not None else 0
        else:
            # Predcition for horizon tta
            timestep_key = f"timestep_{int(timestep)}"
            entry = occupancy_data.get(timestep_key, None)
            predictions = entry.get("predictions", {}) if entry is not None else {}
            occ = predictions.get(f"t+{step}", 0)
            if self.model == 'OP':
                occ = 1 if occ >= self.threshold else 0  # Binarized occupancy

        return occ


    def predict(self, occupancy_data: dict) -> float:

        """
        Computes the advisory speed for the ego vehicle
        based on predicted occupancy states for both VRUs and vehicles, and distances to stop lines.

        Returns:
            action (float): The recommended speed for the ego vehicle.
        """

        if self.vehicle_id in self.traci.vehicle.getIDList():

            road_id = self.traci.vehicle.getRoadID(self.vehicle_id)
            current_speed = self.traci.vehicle.getSpeed(self.vehicle_id)
            self.logger.debug(f'Speed: {round(current_speed, 2)}')

            if current_speed == 0:
                self.stopping = True

            if (road_id == 'E0') and (abs(current_speed) > 0.01):

                pos_on_lane = self.traci.vehicle.getLanePosition(self.vehicle_id)
                current_distance = 150 - pos_on_lane
                self.logger.debug(f'Distance Entry: {current_distance}')

                tta = round((current_distance / current_speed))
                self.logger.debug(f'Time-to-arrival at stopline: {tta}')

                if 1 <= tta <= 5:
                    occupancies = []

                    occ = self.get_occupancy(tta, occupancy_data)
                    if occ == 1: # if occupied
                        self.logger.debug(f'Conflict at horizon {tta}')
                        occupancies.append(tta)

                    # Check occupancy duration (only available if tta < 5)
                    if occupancies:
                        for step in range(tta+1, 6):
                            occ = self.get_occupancy(step, occupancy_data)
                            if occ == 1:
                                self.logger.debug(f'Conflict at horizon {step}')
                                occupancies.append(step)

                        advisory_speed = self.calculate_speedAdvisory('r', occupancies[-1], current_distance)
                        self.advisory_speed_initialized = True

                        if (advisory_speed < current_speed) & (current_speed < self.max_speed):
                            for step in range(1, tta):
                                occ = self.get_occupancy(step, occupancy_data)
                                if occ == 1:
                                    self.logger.debug(f'Conflict at horizon {step}')
                                    occupancies.append(step)

                            # Check if possible to accelerate
                            if occupancies:
                                if (occupancies[-1]) != (tta - 1):
                                    self.logger.debug(f'Accelerate')
                                    advisory_speed = self.calculate_speedAdvisory('r', occupancies[-1], current_distance)

                    # If not occupied at tta
                    else:
                        # If speed previously adapted
                        if self.advisory_speed_initialized == True:

                            for step in range(1, tta):
                                occ = self.get_occupancy(step, occupancy_data)
                                if occ == 1:
                                    self.logger.debug(f'Conflict at horizon {step}')
                                    occupancies.append(step)

                            # Check if possible to accelerate
                            if occupancies:
                                if (occupancies[-1]) != (tta - 1):
                                    self.logger.debug(f'Accelerate')
                                    advisory_speed = self.calculate_speedAdvisory('r', occupancies[-1], current_distance)
                                else:
                                    advisory_speed = current_speed
                            # Check current vehicle behavior
                            else:
                                if self.traci.vehicle.getAcceleration(self.vehicle_id) >= 0:
                                    if self.stopping == True:
                                        advisory_speed = self.max_speed
                                    else:
                                        advisory_speed = current_speed
                                else:
                                    advisory_speed = current_speed
                        else:
                            advisory_speed = self.max_speed  #If speed not previously adapted, keep max speed
                # Keep max speed if not in prediction window
                else:
                    advisory_speed = self.max_speed
            # Keep max speed if not on approach or accelerate when stopping
            else:
                advisory_speed = self.max_speed

            self.advisory_speed = advisory_speed

            # Check for interference from SUMO model
            if self.advisories:
                if current_speed < self.advisories[-1]:
                    self.advisory_speed = self.max_speed
            self.advisories.append(self.advisory_speed)

            self.logger.debug(f'Advisory speed: {self.advisory_speed}')

        return self.advisory_speed, None


if __name__ == "__main__":
    raise NotImplementedError("This script is not intended to be run directly.")