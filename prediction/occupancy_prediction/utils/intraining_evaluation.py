import numpy as np
import torch
from typing import Optional, Tuple, Dict, Union, List
import wandb
from collections import defaultdict
import logging


class InTrainingEvaluator:
    """
    Creates the model evaluator.

    Args:
        logger (logging.Logger): Logger instance for status messages.
    """

    def __init__(self, logger: logging.Logger) -> None:
        self.logger = logger

        self.loss = []
        self.additional_losses = defaultdict(list)
        self.additional_information = defaultdict(list)
        self.epoch_counter = 0
        self.predictions_counter = 0

        self.all_val_outputs = []
        self.all_val_targets = []
        # Stores one threshold per logit
        self.best_thresholds = None


    def collect(
        self,
        loss: float,
        additional_loss_information: Dict,
        batch: List[torch.Tensor],
        outputs: torch.Tensor,
        train: bool = True,
        test: bool = False,
    ) -> None:
        """
        Collects loss and additional information during training.

        Args:
            loss (float): The loss value for the current batch.
            additional_loss_information (dict): Additional loss information.
            batch (List[torch.Tensor]): Batch data, tuple of (input_tensor, target_tensor, indexes).
            outputs (torch.Tensor): Model outputs.
            train (bool): Whether in training mode.
            test (bool): Whether in testing mode.
        """

        self.loss.append(loss)

        # Collect additional losses
        self.additional_losses['binary_loss'].append(additional_loss_information.get('bce_loss', 0.0))

        targets = batch[1].to(outputs.device)  # shape: (batch, horizon)
        assert targets.ndim == 2 and targets.shape[1] == 5

        probs = torch.sigmoid(outputs)

        # Accuracy and positive rate per logit
        if self.best_thresholds is not None:
            for i, t in enumerate(self.best_thresholds):
                preds_i = (probs[..., i] > t).float()
                acc_i = (preds_i == targets[..., i]).float().mean().item()
                self.additional_information[f'accuracy_logit_{i}'].append(acc_i)
                self.additional_information[f'mean_prob_logit_{i}'].append(probs[..., i].mean().item())

        # For validation, store outputs & targets
        if not train and not test:
            self.all_val_outputs.append(outputs.detach().cpu())
            self.all_val_targets.append(targets.detach().cpu())

    def return_collection(
            self,
            print_output: bool = False,
            train: bool = True,
            test: bool = False,
            return_loss: bool = False
    ) -> Optional[Union[Tuple[float, Dict[str, float]], None]]:
        """
        Returns the collected statistics and logs them.

        Args:
            print_output (bool, optional): Whether to print the output. Defaults to False.
            train (bool, optional): Whether it's training mode. Defaults to True.
            test (bool, optional): Whether it's testing mode. Defaults to False.
            return_loss (bool, optional): Whether to return the loss. Defaults to False.

        Returns:
            loss (float, optional): The mean loss if return_loss is True.
            return_dict (Dict, optional): The metric values if return_loss is True, containing:
                - 'loss': Mean training/validation/test loss.
                - <key>: Mean of each additional loss or performance metric.
                - For test mode: Distance-based statistics.
        """

        # Increment the epoch counter
        if train:
            self.epoch_counter += 1
        if test:
            self.predictions_counter += 1

        return_dict = {}

        # Compute mean loss
        loss = np.mean(self.loss).item() if self.loss else 0.0
        return_dict['loss'] = loss

        return_dict['binary_loss'] = np.mean(self.additional_losses['binary_loss']).item() if self.additional_losses['binary_loss'] else 0.0
        # Accuracy & positive rate averages (all logits)
        if self.best_thresholds is not None:
            for i in range(len(self.best_thresholds)):
                return_dict[f'accuracy_logit_{i}'] = np.mean(
                    self.additional_information.get(f'accuracy_logit_{i}', [0.0]))
                return_dict[f'mean_prob_logit_{i}'] = np.mean(
                    self.additional_information.get(f'mean_prob_logit_{i}', [0.0]))

        self.best_thresholds = [0.5, 0.5, 0.5, 0.5, 0.5]

        self._reset()

        # Add prefixes for validation/test
        if not train and not test:
            return_dict = {('val_' + key): value for key, value in return_dict.items()}
        if not train and test:
            return_dict = {('test_' + key): value for key, value in return_dict.items()}

        if print_output:
            self.logger.info(", ".join(f"{key}: {value:.4f}" for key, value in return_dict.items()))

        # Log to wandb
        step = self.epoch_counter if not test else self.epoch_counter + self.predictions_counter
        wandb.log(return_dict, step=step)

        if return_loss:
            return loss, return_dict


    def _reset(self) -> None:
        """Resets the stored losses and additional information."""
        self.loss.clear()
        self.additional_losses.clear()
        self.additional_information.clear()

        self.all_val_outputs.clear()
        self.all_val_targets.clear()


if __name__ == "__main__":
    raise NotImplementedError("This script is not meant to be executed")
