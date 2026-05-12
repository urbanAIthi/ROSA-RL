import logging
import torch


class Visualizer:
    """
    Visualizes model results for a given roundabout scenario based on test data.

    Args:
        logger (logging.Logger): Logger instance used to log status and debugging information.
    """

    def __init__(self, logger: logging.Logger) -> None:
        self.logger = logger

    def log_outputs(self, input_tensor: torch.Tensor, target_tensor: torch.Tensor, output_tensor: torch.Tensor, threshold: float) -> None:
        """
            Logs ground truth and predicted occupancy for each sample in a batch.

        Args:
            input_tensor (torch.Tensor): Input sequence tensor of shape (batch_size, max_agents, sequence_length, num_features), containing current agent data.
            target_tensor (torch.Tensor): Tensor of shape (batch_size), containing ground truth occupancy for the prediction step.
            output_tensor (torch.Tensor): Tensor of shape (batch_size), containing occupancy predictions for the prediction step.
        """

        batch_size = input_tensor.shape[0]
        for sample_idx in range(batch_size):
            target = target_tensor[sample_idx].item()
            output_prob = output_tensor[sample_idx].item()
            output = int(output_prob >= threshold)

            match = "YES" if target == output else "NO"
            self.logger.info(f"Sample {sample_idx} | Target: {int(target)} | Output: {output_prob} | Match: {match}")


if __name__ == "__main__":
    raise NotImplementedError("This script is not intended to be run directly.")