import os
import sys
import logging
import configparser
from stable_baselines3.common.monitor import Monitor

from env.environment import SumoEnv


def create_environment(config: configparser.ConfigParser, logger: logging.Logger, sumo_path: str, occupancy_data: dict, experiment_name: str):
    """
    Create environment for RL training.

    Args:
        config (configparser.ConfigParser): Configuration parser object with simulation settings.
        logger (logging.Logger): Logger instance for tracking experiment progress and issues.
        sumo_path (str): Path to the SUMO configuration files.
        occupancy_data (dict): Occupancy status (ground-truth and prediction) per time step.
        experiment_name (str): Name of the experiment.

    Returns:
        env: SumoEnv instance.
    """

    env_class = SumoEnv
    # Initialize the environment and set up monitor for the training
    env = env_class(config, logger, sumo_path, occupancy_data)
    env = Monitor(env, os.path.join('runs', experiment_name))

    return env

class Logger:
    """
    Logging class.
    """
    
    def __init__(self):
        self.log_file_path = None

    def set_log_file(self, log_file_path):
        self.log_file_path = log_file_path
        print('Logging output will be saved to:', log_file_path)
        open(log_file_path, 'a').close()

    def log(self, *args, **kwargs):
        print(*args, **kwargs)

        if self.log_file_path is not None:
            with open(self.log_file_path, 'a') as file:
                print(*args, **kwargs, file=file)


logger = Logger()


def import_sumo_tools():
    """
    Import Python modules from the $SUMO_HOME/tools directory.
    """

    if 'SUMO_HOME' in os.environ:
        tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
        sys.path.append(tools)
    else:
        sys.exit("Please declare environment variable 'SUMO_HOME'")
