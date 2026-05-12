import logging
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
from pathlib import Path

from utils.intraining_evaluation import InTrainingEvaluator
from utils.visualization_utils import Visualizer
from utils.occupancy_evaluation_utils import OccupancyEvaluator
from utils.setup_utils import set_seed

torch.backends.cudnn.benchmark = True


class Tester:
    """
    Tester class to evaluate a trained model on a test dataset.

    Args:
        model (nn.Module): The trained PyTorch model for prediction.
        test_loader (DataLoader): DataLoader providing the test data.
        criterion (MultiFeatureLoss): Loss function used for evaluation.
        device (torch.device): Device on which to perform training (CPU or CUDA).
        evaluator (InTrainingEvaluator): Evaluator object to track and log evaluation metrics.
        roundabout_scenario (str): Name or identifier of the selected roundabout scenario from config.
        path (str): Path for logs/visuals.
        directory (str): Directory to save results.
        prediction_len (int): Number of autoregressive prediction steps.
        radius (float): Scaling factor used to convert normalized coordinates to metric values.
        center_point (Tuple[float, float]): UTM coordinates (x, y) used as the origin for normalization.
        shapefile_path (str): Path to shapefile for visualization.
        visualization_mode (bool): Enables visualization output.
        logger (logging.Logger): Logger instance for status messages.
    """

    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
        evaluator: InTrainingEvaluator,
        roundabout_scenario: str,
        path: str,
        directory: str,
        prediction_len: int,
        radius: int,
        centerpoint: Tuple[float, float],
        shapefile_path: str,
        visualization_mode: bool,
        logger: logging.Logger
    ) -> None:
        self.model = model.to(device)
        self.test_loader = test_loader
        self.criterion = criterion
        self.device = device
        self.evaluator = evaluator
        self.path = path
        self.directory = directory
        self.prediction_len = prediction_len
        self.logger = logger

        self.roundabout_scenario = roundabout_scenario
        self.radius = radius
        self.center_point = centerpoint

        self.shapefile_path = shapefile_path
        self.excel_path = f"{self.directory}/occupancy_states.xlsx"

        # Visualizations
        self.visualization_mode = visualization_mode
        if self.visualization_mode:
            self.visualizer = Visualizer(
                roundabout_scenario=roundabout_scenario,
                radius=self.radius,
                center_point=self.center_point,
                log_dir=self.path,
                logger=self.logger
            )

        # Occupancy Evaluations
        self.occ_evaluator = OccupancyEvaluator(
            roundabout_scenario=roundabout_scenario,
            radius=self.radius,
            center_point=self.center_point
        )

        self.data_entries = []

        # Initialize GradScaler for mixed precision if needed
        self.scaler = torch.amp.GradScaler()


    def process_batch(
            self,
            batch_idx: int,
            batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[float, Dict, Dict, Dict]:
        """
        Processes a single test batch: performs autoregressive prediction, computes loss and evaluation metrics.

        Args:
            batch_idx (int): Index of the current batch in the test loop.
            batch (Tuple[Tensor, Tensor, Tensor]): A tuple containing:
               - input_tensor (Tensor): Shape (batch_size, sequence_length, max_agents, num_features).
               - target_tensor (Tensor): Shape (batch_size, sequence_length, max_agents, num_features).
               - sample_indices (Tensor): Identifiers for each sample in the batch.

        Returns:
            loss.item() (float): Scalar loss value for the batch.
            additional_information (Dict): Dictionary with individual loss component values.
            sample_results (Dict): Occupancy evaluation results per sample.
            batch_results (Dict): Aggregated evaluation metrics per batch.
        """

        self.logger.info(f"Processing Batch {batch_idx}")

        input_tensor, target_tensor, indexes = batch
        input_tensor, target_tensor = input_tensor.to(self.device), target_tensor.to(self.device)

        # Set the first 5 timesteps in the input tensor to zero (data masking)
        input_tensor[:, :5, :, :] = 0
        input_tensor_init = input_tensor

        predictions = []
        # Autoregressive prediction
        for timestep in range(self.prediction_len):
            self.logger.info(f"Processing timestep {timestep} of prediction_len {self.prediction_len}")

            # Perform forward pass using mixed precision
            with torch.amp.autocast(device_type=self.device.type):
                output_tensor = self.model(input_tensor)

            # Log positions per sample
            #if self.visualization_mode:
                #self.visualizer.log_positions(input_tensor, target_tensor, output_tensor)

            # Update input tensor for the next step (autoregressive prediction)
            # Remove the oldest timestep from input
            input_tensor = input_tensor[:, 1:, :, :]  # Shape: (batch_size, sequence_len-1, max_agents, num_features)

            # Apply sigmoid to the first feature (confidence)
            output_tensor[:, :, 0].sigmoid_()
            # Replace static features from index 8 onward with the ground truth (to maintain context)
            output_tensor[:, :, 8:] = target_tensor[:, :, 8:]

            predictions.append(output_tensor)  # Shape: (batch_size, max_agents, num_features)

            # Reshape to match input format: add a time dimension
            # Append new timestep to the input tensor
            input_tensor = torch.cat((input_tensor, output_tensor.unsqueeze(1)), dim=1)

        # Evaluate final timestep prediction
        final_prediction = predictions[-1]
        # Compute total loss and additional metrics
        loss, additional_information = self.criterion(final_prediction, target_tensor)
        # Collect evaluation statistics
        self.evaluator.collect(loss.item(), additional_information, batch, final_prediction)
        # Visualize the batch predictions
        if self.visualization_mode:
            self.visualizer.visualize_batch(input_tensor, target_tensor, final_prediction, batch_idx, self.shapefile_path)
        # Compute occupancy evaluation metrics
        sample_results, batch_results = self.occ_evaluator.evaluate_occupancy_zonewise(target_tensor, final_prediction)
        # Evaluate and track roundabout entry states
        #self.data_entries = self.occ_evaluator.evaluate_entry(target_tensor, final_prediction, batch_idx)

        if self.prediction_len == 5:
            self.occ_evaluator.collect_batch_occupancy(
                batch_timestep_start=batch_idx * self.test_loader.batch_size,
                input_tensor=input_tensor_init[:, -1, :, :].cpu(),
                predictions=predictions,
                polygon_zone=self.occ_evaluator._veh_entry_poly
            )

        return loss.item(), additional_information, sample_results, batch_results


    def test(self) -> None:
        """
        Executes the full test routine across the test dataset
        and calculates zone occupancy metrics for vehicles
        (single zone, OR over agents).
        """

        set_seed(42)
        self.model.eval()

        progress_bar = tqdm(
            total=len(self.test_loader),
            desc="Testing",
            leave=False,
            mininterval=10
        )

        total_tp, total_fp, total_fn, total_tn = 0, 0, 0, 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.test_loader):
                _, _, sample_results, batch_results = self.process_batch(batch_idx, batch)

                self.logger.info(f"Results per sample in batch {batch_idx}: {sample_results}")
                self.logger.info(f"Batch results {batch_idx}: {batch_results}")

                # Accumulate metrics
                total_tp += batch_results["tp"]
                total_fp += batch_results["fp"]
                total_fn += batch_results["fn"]
                total_tn += batch_results["tn"]

                progress_bar.update(1)

        progress_bar.close()

        # Final metrics
        recall = total_tp / max(total_tp + total_fn, 1e-6)
        precision = total_tp / max(total_tp + total_fp, 1e-6)
        f1_score = 2 * (precision * recall) / max(precision + recall, 1e-6)
        accuracy = (total_tp + total_tn) / max(
            total_tp + total_fp + total_fn + total_tn, 1e-6
        )

        self.logger.info("===== PREDICTION LEN =====")
        self.logger.info(self.prediction_len)

        self.logger.info("===== FINAL ZONE OCCUPANCY METRICS (VEHICLE ENTRY) =====")
        self.logger.info(
            f"TP: {total_tp}, FP: {total_fp}, FN: {total_fn}, TN: {total_tn}"
        )
        self.logger.info(
            f"Recall: {recall:.4f}, Precision: {precision:.4f}, "
            f"F1: {f1_score:.4f}, Accuracy: {accuracy:.4f}"
        )

        # Consistency check (for debugging)
        self.logger.info(
            f"Sanity check (TP+FP+FN+TN): {total_tp + total_fp + total_fn + total_tn}"
        )

        # Save JSON file with occupancy results
        output_file = Path(self.directory) / "occupancy_timeseries_TP.json"

        if hasattr(self.occ_evaluator, "occupancy_results") and self.occ_evaluator.occupancy_results:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, "w") as f:
                json.dump(self.occ_evaluator.occupancy_results, f, indent=2)
            self.logger.info(f"Occupancy results saved to {output_file}")
        else:
            self.logger.warning("No occupancy results to save.")

        _, return_dict = self.evaluator.return_collection(
            print_output=True,
            train=False,
            test=True,
            return_loss=True
        )
        self.logger.info(return_dict)


if __name__ == "__main__":
    raise NotImplementedError("This script is not intended to be run directly.")