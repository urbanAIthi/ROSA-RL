import wandb
import shutil
import configparser
import json

import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from env.evaluate import evaluate
from env.eval_performance import evaluate_performance
from utils.helpers import create_experiment_name, set_all_seeds, setup_logging, ensure_traci_closed, Timer
from utils.validators import validate_config
from env.config import algorithm_classes
from env.utils import create_environment
from utils.callbacks import SaveOnBestTrainingRewardCallback


def run(config: configparser.ConfigParser) -> None:
    """
    Executes the complete evaluation pipeline for the selected ROSA agent.

    Args:
        config (configparser.ConfigParser): Parsed configuration file containing all experiment settings.
    """

    # Ensure the selected agent is valid
    assert config.get('General', 'agent') in ['MB', 'RL'], "Unknown ROSA agent"

    # Declare the experiment name
    experiment_name = create_experiment_name(config)
    sumo = config.get('Simulation', 'sumo_project')

    # Create the folder structure for the experiment
    if os.path.exists(os.path.join('runs', experiment_name)):
        shutil.rmtree(os.path.join('runs', experiment_name))
    os.makedirs(os.path.join('runs', experiment_name, 'pre_eval'))
    os.makedirs(os.path.join('runs', experiment_name, 'eval'))
    sumo_path = os.path.join('runs', experiment_name, sumo)
    os.makedirs(sumo_path, exist_ok=True)

    # Save the config and relevant files used for the experiment into the run directory
    for filename in os.listdir(sumo):
        if not filename.startswith('.'):
            src_file = os.path.join(sumo, filename)
            dst_file = os.path.join(sumo_path, filename)
            shutil.copy(src_file, dst_file)
    shutil.copy('config.ini', os.path.join('runs', experiment_name, 'config.ini'))

    # Check for evaluation of trained RL agent
    if config.get('RL-Training', 'trained_agent') != 'None' and config.get('General', 'agent') == 'RL':
        trained_agent = config.get('RL-Training', 'trained_agent')
        shutil.copy(os.path.join('runs', config.get('RL-Training', 'trained_agent'), 'config.ini'), os.path.join('runs', experiment_name, 'config.ini'))
        config = configparser.ConfigParser()
        config.read(os.path.join('runs', experiment_name, 'config.ini'))
    else:
        trained_agent = None

    # Set random seed for reproducibility
    set_all_seeds(config.getint('Simulation', 'seed'))

    # Check if the ROSA config is valid
    validate_config(config)

    # Store the config values for wandb
    wandb_config = {k: v for section in config._sections.values() if isinstance(section, dict) for k, v in section.items()}

    # Initialize experiment tracking with wandb
    wandb.init(
        name=experiment_name,
        project=config.get('wandb', 'project'),
        config=wandb_config,
        sync_tensorboard=True,
        monitor_gym=False,
        save_code=True,
        mode=config.get('wandb', 'mode')
    )

    # Setup logging
    logger = setup_logging(experiment_name)
    logger.info(f'Starting experiment {experiment_name}')

    # Load prediction and input dataset
    prediction_model = config.get('Prediction', 'model')
    if prediction_model == 'TP':
        file_name = config.get('Prediction', 'model_path_TP')
    elif prediction_model == 'OP':
        file_name = config.get('Prediction', 'model_path_OP')
    with open(file_name, "r") as f:
        occupancy_data = json.load(f)

    # ===== Pre-Evaluation =====
    # Run baseline evaluation without ROSA and save the results
    timer = Timer(experiment_name)
    (
        reward_sums_pre,
        time_on_sites_pre,
        co2_emissions_pre,
        fuel_consumptions_pre,
        waiting_times_pre,
        energy_consumptions_pre,
        number_stops_pre
    ) = evaluate(
        config,
        logger,
        os.path.join('runs', experiment_name, 'pre_eval'),
        sumo_path,
        occupancy_data,
        pre_eval=True,
    )
    timer.stop()

    # ===== Speed Optimization =====
    # ************* Model-based ROSA
    # Evaluate the model-based ROSA agent (mb has no training phase)
    if config.get('General', 'agent') == 'MB':
        reward_sums, time_on_sites, co2_emissions, fuel_consumptions, waiting_times, energy_consumptions, number_stops = evaluate(
            config, logger, os.path.join('runs', experiment_name, 'eval'), sumo_path, occupancy_data, pre_eval=False)

    # ************* RL-based ROSA
    elif config.get('General', 'agent') == 'RL':
        # Initialize the environment and set up monitor for the training
        env = create_environment(config, logger, sumo_path, occupancy_data, experiment_name) 

        rl_agent_class = algorithm_classes[config.get('RL-Training', 'rl_agent')]
        agent = rl_agent_class("MlpPolicy", env, verbose=1, tensorboard_log=f"runs/{experiment_name}")

        # Create callback to save the best model during training
        callback = SaveOnBestTrainingRewardCallback(check_freq=10_000, log_dir=os.path.join('runs', experiment_name))  
        if os.path.exists(os.path.join('runs', experiment_name, 'best_model')):
            shutil.rmtree((os.path.join('runs', experiment_name, 'best_model')))

        if trained_agent == None:
            timer = Timer(experiment_name)
            agent.learn(total_timesteps=config.getint('RL-Training', 'num_steps'), callback=callback)
            agent.save(os.path.join('runs', experiment_name, 'trained_agent'))
            timer.stop()
            ensure_traci_closed()
        else:
            # Evaluate existing agent
            # Save the config used for the experiment into the run directory
            shutil.copy(os.path.join('runs', trained_agent, 'best_model.zip'), os.path.join('runs', experiment_name, 'best_model.zip'))

        # Run the evaluation of the current policy
        # Load the best model and evaluate it. Save the results
        (
            reward_sums,
            time_on_sites,
            co2_emissions,
            fuel_consumptions,
            waiting_times,
            energy_consumptions,
            number_stops,
        ) = evaluate(
            config,
            logger,
            os.path.join('runs', experiment_name, 'eval'),
            sumo_path,
            occupancy_data,
            pre_eval=False,
        )
        ensure_traci_closed()

    # ===== Performance Evaluation =====
    # Evaluate the difference between baseline and ROSA agent
    evaluations = eval(config.get('Simulation', 'evaluations'))

    metrics = ['energy_consumption', 'co2_emission', 'fuel_consumption', 'time_on_site', 'waiting_time', 'number_stops']
    pre_eval_data = [energy_consumptions_pre, co2_emissions_pre, fuel_consumptions_pre, time_on_sites_pre, waiting_times_pre, number_stops_pre]
    eval_data = [energy_consumptions, co2_emissions, fuel_consumptions, time_on_sites, waiting_times, number_stops]

    # Write performance evaluation to Excel
    evaluate_performance(experiment_name, evaluations, metrics, pre_eval_data, eval_data)

    # Save config to wandb for reproducibility and sharing
    wandb.save(os.path.join('config.ini'))


if __name__ == '__main__':
    config = configparser.ConfigParser()
    config.read("config.ini")
    run(config)



