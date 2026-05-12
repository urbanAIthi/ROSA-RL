import logging
from typing import Dict, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score
import json
from pathlib import Path
import numpy as np

from utils.intraining_evaluation import InTrainingEvaluator
from utils.visualization_utils import Visualizer
from utils.occupancy_evaluation_utils import OccupancyEvaluator
from utils.setup_utils import set_seed
from collections import defaultdict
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
        directory (str): Directory to save results.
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
        directory: str,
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
        self.directory = directory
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
                logger=self.logger
            )

        # Occupancy Evaluations
        self.occ_evaluator = OccupancyEvaluator(
            roundabout_scenario=roundabout_scenario,
            radius=self.radius,
            center_point=self.center_point
        )

        # Initialize GradScaler for mixed precision if needed
        self.scaler = torch.amp.GradScaler()

        self.all_test_probs = defaultdict(list)
        self.all_test_targets = defaultdict(list)

    def process_batch(
            self,
            batch_idx: int,
            batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[float, Dict, Dict, Dict]:
        """
        Processes a single test batch: performs prediction, computes loss and evaluation metrics.

        Args:
            batch_idx (int): Index of the current batch in the test loop.
            batch (Tuple[Tensor, Tensor, Tensor]): A tuple containing:
               - input_tensor (Tensor): Shape (batch_size, sequence_length, max_agents, num_features).
               - target_tensor (Tensor): Shape (batch_size, 5).
               - sample_indices (Tensor): Identifiers for each sample in the batch.

        Returns:
            loss.item() (float): Scalar loss value for the batch.
            additional_information (Dict): Dictionary with individual loss component values.
            sample_results_per_logit (Dict): Occupancy evaluation results per sample and prediction logit.
            batch_results_per_logit (Dict): Aggregated evaluation metrics per batch and prediction logit.
        """

        self.logger.info(f"Processing Batch {batch_idx}")

        input_tensor, target_tensor, indexes = batch
        input_tensor, target_tensor = input_tensor.to(self.device), target_tensor.to(self.device)

        # Perform forward pass using mixed precision
        with torch.amp.autocast(device_type=self.device.type):
            output_tensor = self.model(input_tensor)  # Shape: (batch_size, 5)

        # Cast target to same dtype as final_prediction
        target_tensor = target_tensor.to(output_tensor.dtype)
        # Compute total loss and additional metrics
        loss, additional_information = self.criterion(output_tensor, target_tensor)
        # Collect evaluation statistics
        self.evaluator.collect(loss.item(), additional_information, batch, output_tensor, train=False, test=True)

        # Evaluate occupancy per logit
        sample_results_per_logit = []
        batch_results_per_logit = []
        final_prediction = torch.sigmoid(output_tensor)

        self.occ_evaluator.collect_batch_occupancy(
            batch_timestep_start=batch_idx * self.test_loader.batch_size,
            input_tensor=input_tensor[:, -1, :, :].cpu(),  # only the current time step
            output_probs_batch=final_prediction.detach().cpu().numpy(),
            polygon_zone=self.occ_evaluator._veh_entry_poly
        )

        for logit_idx in range(final_prediction.shape[-1]):
            p = final_prediction[..., logit_idx].detach().cpu().reshape(-1)
            t = target_tensor[..., logit_idx].detach().cpu().reshape(-1)

            self.all_test_probs[logit_idx].append(p)
            self.all_test_targets[logit_idx].append(t)

        thresholds = self.evaluator.best_thresholds  # List of 5 thresholds, one per logit
        for logit_idx, threshold in enumerate(thresholds):
            pred_logit = final_prediction[..., logit_idx]
            target_logit = target_tensor[..., logit_idx]

            # Visualize positions for this logit
            self.visualizer.log_outputs(input_tensor, target_logit, pred_logit, threshold)

            sample_results, batch_results = self.occ_evaluator.evaluate_occupancy(target_logit, pred_logit, threshold)
            sample_results_per_logit.append(sample_results)
            batch_results_per_logit.append(batch_results)

        return loss.item(), additional_information, sample_results_per_logit, batch_results_per_logit

    def test(self) -> None:
        """
        Executes the full test routine across the test dataset, calculates and logs occupancy metrics.
        """

        set_seed(42)
        self.model.eval()
        progress_bar = tqdm(total=len(self.test_loader), desc='Testing', leave=False, mininterval=10)

        num_logits = len(self.evaluator.best_thresholds)
        all_logit_results = [[] for _ in range(num_logits)]  # Store batch_results per logit

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.test_loader):
                # Process the batch and get evaluation results
                _, _, sample_results_per_logit, batch_results_per_logit = self.process_batch(batch_idx, batch)

                for logit_idx, batch_results in enumerate(batch_results_per_logit):
                    all_logit_results[logit_idx].append(batch_results)

                progress_bar.update(1)

            # Compute final metrics per logit
            for logit_idx, logit_metrics in enumerate(all_logit_results):
                total_tp = sum([m["tp"] for m in logit_metrics])
                total_fp = sum([m["fp"] for m in logit_metrics])
                total_fn = sum([m["fn"] for m in logit_metrics])
                total_tn = sum([m["tn"] for m in logit_metrics])

                recall = total_tp / max(total_tp + total_fn, 1e-6)
                precision = total_tp / max(total_tp + total_fp, 1e-6)
                f1 = 2 * (precision * recall) / max(precision + recall, 1e-6)
                accuracy = (total_tp + total_tn) / max(total_tp + total_fp + total_fn + total_tn, 1e-6)

                self.logger.info(f"===== LOGIT {logit_idx} =====")
                self.logger.info(f"TP: {total_tp}, FP: {total_fp}, FN: {total_fn}, TN: {total_tn}")
                self.logger.info(f"Recall: {recall:.4f}, Precision: {precision:.4f}, F1: {f1:.4f}, Accuracy: {accuracy:.4f}")

                # Consistency check (for debugging)
                self.logger.info(f"Sanity check (TP+FP+FN+TN): {total_tp + total_fp + total_fn + total_tn}")

            self.logger.info("===== ROC-AUC / PR-AUC Evaluation =====")

            for logit_idx in sorted(self.all_test_probs.keys()):
                probs = torch.cat(self.all_test_probs[logit_idx]).numpy()
                targets = torch.cat(self.all_test_targets[logit_idx]).numpy()

                # Safety checks
                if np.unique(targets).size < 2:
                    self.logger.warning(
                        f"LOGIT {logit_idx}: Only one class present, skipping ROC/PR AUC."
                    )
                    continue

                roc_auc = roc_auc_score(targets, probs)
                pr_auc = average_precision_score(targets, probs)
                baseline = targets.mean()

                self.logger.info(
                    f"LOGIT {logit_idx}: "
                    f"ROC-AUC = {roc_auc:.4f}, "
                    f"PR-AUC = {pr_auc:.4f} (baseline={baseline:.4f})"
                )

            # Save JSON file with occupancy results
            output_file = Path(self.directory) / "occupancy_timeseries_OP.json"

            if hasattr(self.occ_evaluator, "occupancy_results") and self.occ_evaluator.occupancy_results:
                output_file.parent.mkdir(parents=True, exist_ok=True)
                with open(output_file, "w") as f:
                    json.dump(self.occ_evaluator.occupancy_results, f, indent=2)
                self.logger.info(f"Occupancy results saved to {output_file}")
            else:
                self.logger.warning("No occupancy results to save.")

            _, return_dict = self.evaluator.return_collection(print_output=True, train=False, test=True, return_loss=True)
            self.logger.info(return_dict)


if __name__ == "__main__":
    raise NotImplementedError("This script is not intended to be run directly.")