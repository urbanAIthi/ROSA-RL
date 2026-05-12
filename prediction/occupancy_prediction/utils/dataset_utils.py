import os
import math
import torch
import logging
import pandas as pd
import yaml
from tqdm import tqdm
from typing import Optional, Tuple, List, Union
from torch.utils.data import Dataset
from einops import rearrange
from collections import Counter


class SequenceDataset(Dataset):
    """
    Preprocesses the trajectory dataset for training, validation, testing.

    Args:
        dataset_path (str): Path to the dataset folder
        sequence_len (int): Number of historical timesteps to use as input sequence.
        max_agents (int): Maximum number of agents considered per scene
        split (tuple): Tuple specifying start and end index to split the dataset (e.g. for train/test split).
        radius (int): Radius (in pixels or meters) around the centerpoint to crop the scene and normalize data.
        centerpoint (tuple): Center point (x, y) to crop the scene and normalize data.
        loop (Optional[int]): Optional limit for how many files/samples to load.
    """

    def __init__(self, dataset_path: List[str], train_stats_path: str, logger: logging.Logger, sequence_len: int = 8, max_agents: int = 100,
                 split: tuple = None, radius: int = None, centerpoint: Tuple[int, int] = None, loop: Optional[int] = None, mean_std: Optional[dict] = None) -> None:

        self.logger = logger

        if split is not None:
            assert len(split) == len(dataset_path), "Split must have the same length as the dataset_path"
        else:
            split = [None] * len(dataset_path)

        self.dataset = None
        for path, split in tqdm(zip(dataset_path, split), desc='Loading datasets'):
            name = path.split('/')[-1]
            current_dataset = pd.read_pickle(os.path.join(path, 'dataset.pkl'))
            current_dataset = current_dataset.reset_index(drop=True)
            current_dataset['dataset_name'] = name

            # Only keep a split of the dataset for training/validation/testing
            current_dataset = self._split_dataset(current_dataset, split)

            # Only keep the loop specified
            if loop is not None:
                current_dataset = current_dataset[current_dataset['loop'] == loop]

            if self.dataset is None:
                self.dataset = current_dataset
            else:
                self.dataset = pd.concat([self.dataset, current_dataset], ignore_index=True)

        self.sequence_len = sequence_len
        self.max_agents = max_agents
        self.horizon = 5

        if radius is not None:
            self.radius = radius
        if centerpoint is not None:
            self.center_point = centerpoint

        # Encode agent types
        self.type_encoding = {
            "Pedestrian": 0,
            "Bicycle": 1,
            "Motorcycle": 2,
            "Car": 3,
            "Medium Vehicle": 4,
            "Heavy Vehicle": 5,
            "Trailer": 6,
            "Bus": 7
        }

        # Compute mean and standard deviation values for normalization
        if mean_std is None:
            # Computing from training dataset
            self._compute_mean_std(train_stats_path)
            # Saving for validation/test
            self.mean_std = {
                "mean_speed": self.mean_speed,
                "std_speed": self.std_speed,
                "mean_acceleration_lat": self.mean_acceleration_lat,
                "std_acceleration_lat": self.std_acceleration_lat,
                "mean_acceleration_tan": self.mean_acceleration_tan,
                "std_acceleration_tan": self.std_acceleration_tan
            }
        else:
            # Using pre-saved values for validation/test
            self.mean_speed = mean_std["mean_speed"]
            self.std_speed = mean_std["std_speed"]
            self.mean_acceleration_lat = mean_std["mean_acceleration_lat"]
            self.std_acceleration_lat = mean_std["std_acceleration_lat"]
            self.mean_acceleration_tan = mean_std["mean_acceleration_tan"]
            self.std_acceleration_tan = mean_std["std_acceleration_tan"]
            self.mean_std = mean_std

        self._get_allowed_indexes()  # Create self.allowed_indexes
        self._create_inputs()  # Create self.input_tensors
        self._create_targets()  # Create self.target_tensors


    def __len__(self) -> int:
        return len(self.allowed_indexes)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Creates input and target tensors.

        Args:
            idx (int): Index of the dataset to retrieve

        Returns:
            input_tensor (torch.Tensor): Input tensor of shape (sequence_len, max_agents, num_features)
            target_tensor (torch.Tensor): Target tensor of shape (max_agents, num_features)
            index (int): Index of the dataset
        """

        index = self.allowed_indexes[idx]

        # Get the sequence datapoint IDs
        sequence_indexes = list(range(index - self.sequence_len + 1, index + 1))
        sequence_datapoint_ids = [self.dataset.loc[i, 'id'] for i in sequence_indexes] # Also includes the current timestep

         # Retrieve sequence agents → all agents present within sequence timesteps
        sequence_agent_ids = set()
        agent_frequency = Counter()  # Counter for the frequency of agent IDs
        for sequence_datapoint_id in sequence_datapoint_ids:
            # Extract all agent IDs from the sequence datapoints
            sequence_agents = self.input_information.get(sequence_datapoint_id, {}).keys()
            # Update the set with agent IDs seen in the sequence
            sequence_agent_ids.update(sequence_agents)
            # Update the frequency counter for each agent ID
            agent_frequency.update(sequence_agents)

        # Get the target datapoint ID
        target_datapoint_id = self.dataset.loc[index, 'id']

        # Retrieve target tensor -> zone occupancy for horizon, target_tensor shape: (horizon,) -> occupancy for t+1 … t+5
        target_tensor = self.target_information.get(target_datapoint_id, torch.zeros(self.horizon, dtype=torch.float32))

        # Ensure the number of agents does not exceed the defined maximum
        assert len(sequence_agent_ids) <= self.max_agents

        # Prepare the input tensor
        input_tensor_list = []
        # For each agent, gather its features across the full sequence length
        for agent_id in sequence_agent_ids:
            agent_sequence = []
            # Iterate through all timesteps in the sequence
            for sequence_datapoint_id in sequence_datapoint_ids:
                # Get all agent observations at the current timestep
                agent_info = self.input_information.get(sequence_datapoint_id, {})

                if agent_id in agent_info:
                    # Agent is visible at this timestep – use actual features
                    agent_tensor = agent_info[agent_id]
                    agent_sequence.append(agent_tensor)
                else:
                    # Agent not observed at this timestep but exists in the future (sequence_len or target) – insert placeholder with logit only
                    agent_sequence.append(torch.tensor([0.0] * 8))

            # Stack all timestep tensors into one tensor per agent: shape (sequence_len, num_features)
            agent_sequence = torch.stack(agent_sequence)
            input_tensor_list.append(agent_sequence)

        # If no agents are present, return a fully zero-initialized tensor
        if len(input_tensor_list) == 0:
            input_tensor = torch.zeros(self.sequence_len, self.max_agents, 8)
        else:
            # Combine all agent tensors into a single tensor: shape (num_agents, sequence_len, num_features)
            input_tensor_stacked = torch.stack(input_tensor_list)  # Stack the input tensors
            input_tensor_stacked = rearrange(input_tensor_stacked, 'v s c -> s v c')  # Rearrange
            # Initialize the full input tensor with zeros
            input_tensor = torch.zeros(self.sequence_len, self.max_agents, 8)
            # Fill in the available agent data
            input_tensor[:, :len(sequence_agent_ids), :] = input_tensor_stacked

        return input_tensor, target_tensor, index


    def _get_allowed_indexes(self) -> None:
        """
          Identifies all valid sample indexes in the dataset that can be used for training or evaluation, i.e., for which
          a complete input sequence and prediction horizon are available.
        """

        # Initialize allowed indexes
        self.allowed_indexes = []

        # Group the dataset by 'dataset_name' and 'loop'
        grouped = self.dataset.groupby(['dataset_name', 'loop'])

        for (dataset_name, loop), group in tqdm(grouped, desc='Finding allowed indexes'):
            # Sort the group by timestep to maintain temporal order
            group = group.sort_values('timestep').reset_index()
            indices = group['index'].tolist()

            if len(indices) >= (8 + 5):
                # Start from index (sequence_len - 1) to ensure enough history is available
                for i in range(8 - 1, len(indices) - 5):
                    self.allowed_indexes.append(indices[i])


    def _create_inputs(self) -> None:
        """
        Creates input feature vectors per agent. Features are normalized:
            - Position is normalized relative to the centerpoint and radius.
            - Speed and acceleration is normalized via Z-Score (standardization).
            - Orientation is normalized via sinus and cosinus of the heading angle.
            - Agent type is represented by a numerical value ranging from 0 to 7.
            - Route information/exit is represented by a four-dimensional one-hot-encoded vector.
        """

        # Prepare input tensors for all data points
        self.input_information = {}

        for data in tqdm(self.dataset.itertuples(), total=len(self.dataset), desc="Preparing input tensors"):
            processed_agent_information = {}

            for agent_id, agent_data in data.agent_information.items():
                unknown_type = len(self.type_encoding)

                normalized_features = [
                    (agent_data['position'][0] - self.center_point[0]) / self.radius,
                    (agent_data['position'][1] - self.center_point[1]) / self.radius,
                    (agent_data['speed'] - self.mean_speed) / self.std_speed,
                    (agent_data['acceleration_lat'] - self.mean_acceleration_lat) / self.std_acceleration_lat,
                    (agent_data['acceleration_tan'] - self.mean_acceleration_tan) / self.std_acceleration_tan,
                    math.sin(agent_data['angle']),
                    math.cos(agent_data['angle']),
                    self.type_encoding.get(agent_data['type'], unknown_type),
                ]

                # Calculate the distance and filter agents within a unit radius
                distance = math.sqrt(normalized_features[0] ** 2 + normalized_features[1] ** 2)
                if distance <= 1:
                    processed_agent_information[agent_id] = torch.tensor(normalized_features)

            # Store processed agent information for this data point
            self.input_information[data.id] = processed_agent_information


    def _create_targets(self) -> None:
        """
        Creates global binary target tensors based on zone occupancy:
            - If at least one agent occupies the zone (occupied_zone == 1), target = 1
            - Else, target = 0
        """

        self.target_information = {}

        # Occupancy[t] = 0/1 depending on whether any agent occupies the zone at time t
        occupancy = {}

        for data in tqdm(self.dataset.itertuples(), total=len(self.dataset), desc="Preparing occupancy vector"):
            # Check whether any agent occupies the zone
            occupied = 0
            for agent_id, agent_data in data.agent_information.items():
                if agent_data['occupied_zone'] == 1:
                    occupied = 1
                    break
            occupancy[data.id] = occupied

        # Now create future targets using dataset positions
        for idx, data in tqdm(enumerate(self.dataset.itertuples()), total=len(self.dataset),
                              desc="Preparing target tensors"):
            future_targets = []
            for k in range(1, self.horizon + 1):
                future_idx = idx + k
                if future_idx < len(self.dataset):
                    future_id = self.dataset.iloc[future_idx]['id']
                    future_targets.append(float(occupancy[future_id]))
                else:
                    # Pad with 0 if beyond dataset
                    future_targets.append(0.0)

            self.target_information[data.id] = torch.tensor(future_targets, dtype=torch.float32)


    def _split_dataset(self,
            dataset: pd.DataFrame,
            splits: Union[Tuple[Union[int, float, str], Union[int, float, str]], List[
                Tuple[Union[int, float, str], Union[int, float, str]]]]
    ) -> pd.DataFrame:
        """
        Splits the dataset based on the provided index or ratio ranges.

        Args:
            dataset (pd.DataFrame): The full dataset to be split.
            splits (tuple or list of tuples): Start and end indices or fractions. Examples: (0.0, 0.8), [(':', 0.5), (0.8, ':')]

        Returns:
            pd.DataFrame: The concatenated subset(s) of the dataset based on the split ranges.
        """

        if splits is not None:
            # If splits is a list of split ranges (e.g., multiple intervals)
            if isinstance(splits, list):
                datasets = []
                for split in splits:
                    # Determine the start index:
                    # If ':' is given, start from beginning (0),
                    # If a float, interpret it as a proportion of dataset length,
                    # Otherwise, use the integer directly.
                    start = 0 if split[0] == ':' else (
                        int(split[0] * len(dataset)) if isinstance(split[0], float) else split[0]
                    )
                    # Determine the end index
                    end = len(dataset) if split[1] == ':' else (
                        int(split[1] * len(dataset)) if isinstance(split[1], float) else split[1]
                    )
                    # Append the selected slice of the dataset
                    datasets.append(dataset.iloc[start:end])
                # Concatenate all slices into one dataset and reset indices
                return pd.concat(datasets, ignore_index=True)
            else:
                # Single split range (tuple or list of two elements)
                # Determine the start index
                start = 0 if splits[0] == ':' else (
                    int(splits[0] * len(dataset)) if isinstance(splits[0], float) else splits[0]
                )
                # Determine the end index
                end = len(dataset) if splits[1] == ':' else (
                    int(splits[1] * len(dataset)) if isinstance(splits[1], float) else splits[1]
                )
                # Return the sliced dataset
                dataset = dataset.iloc[start:end]
                return dataset
        else:
            # If no splits provided, return the full dataset unchanged
            return dataset


    def _compute_mean_std(self, train_stats_path: str) -> None:
        """
        Computes the mean and standard deviation of speed, lateral acceleration,
        and tangential acceleration across all agents in the dataset.
        Will be used for feature normalization (Z-Score).
        """

        speeds = []
        accelerations_lat = []
        accelerations_tan = []

        # Iterate over all rows in the dataset
        for _, row in self.dataset.iterrows():
            if 'agent_information' in row:
                # Iterate over all agents in the row
                for agent_id, agent_data in row['agent_information'].items():
                    speeds.append(agent_data['speed'])
                    accelerations_lat.append(agent_data['acceleration_lat'])
                    accelerations_tan.append(agent_data['acceleration_tan'])

        # Convert lists to tensors and compute statistics if data exists
        if speeds and accelerations_lat and accelerations_tan:
            speeds = torch.tensor(speeds, dtype=torch.float32)
            accelerations_lat = torch.tensor(accelerations_lat, dtype=torch.float32)
            accelerations_tan = torch.tensor(accelerations_tan, dtype=torch.float32)

            self.mean_speed = speeds.mean().item()
            self.std_speed = speeds.std().item()
            self.mean_acceleration_lat = accelerations_lat.mean().item()
            self.std_acceleration_lat = accelerations_lat.std().item()
            self.mean_acceleration_tan = accelerations_tan.mean().item()
            self.std_acceleration_tan = accelerations_tan.std().item()

        else:
            # Use fallback values if no data is available
            self.mean_speed, self.std_speed = 0.0, 1.0
            self.mean_acceleration_lat, self.std_acceleration_lat = 0.0, 1.0
            self.mean_acceleration_tan, self.std_acceleration_tan = 0.0, 1.0

        # Save results to YAML
        train_stats = {
                "mean_speed": self.mean_speed,
                "std_speed": self.std_speed,
                "mean_acceleration_lat": self.mean_acceleration_lat,
                "std_acceleration_lat": self.std_acceleration_lat,
                "mean_acceleration_tan": self.mean_acceleration_tan,
                "std_acceleration_tan": self.std_acceleration_tan,
        }

        # Ensure path is a file path
        train_stats_file = os.path.join(train_stats_path, 'train_stats.yaml')
        with open(train_stats_file, "w") as f:
            yaml.safe_dump(train_stats, f)

        self.logger.info(f"Train stats saved to {train_stats_file}")


if __name__ == "__main__":
    raise NotImplementedError("This script is not meant to be executed")
