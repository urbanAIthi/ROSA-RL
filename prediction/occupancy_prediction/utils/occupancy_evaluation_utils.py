import json
import os
import geopandas as gpd
import pyproj
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Union
from shapely.geometry import Point, shape


def transform_geojson_to_utm(path: Union[str, Path], epsg_code: int = 32632) -> gpd.GeoDataFrame:
    """
    Loads a GeoJSON file, transforms it to the UTM coordinate system, and returns as a GeoDataFrame.

    Args:
        path (str): Path to the GeoJSON file.
        epsg_code (int): EPSG code for the UTM projection.

    Returns:
        gpd.GeoDataFrame: GeoDataFrame with transformed polygons.
    """

    path = Path(path)
    # Create a Coordinate Reference System (CRS) object for the specified UTM projection
    utm_crs = pyproj.CRS.from_epsg(epsg_code)

    with path.open("r", encoding="utf-8") as fp:
        geojson = json.load(fp)

    feats = []
    # Set up a transformer to convert from WGS84 (lat/lon) to UTM
    transformer = pyproj.Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
    # Iterate through each feature in the GeoJSON
    for feat in geojson["features"]:
        # Convert the geometry into a shapely Polygon object
        poly = shape(feat["geometry"])
        # Apply coordinate transformation to all exterior points of the polygon
        coords = [transformer.transform(x, y) for x, y in poly.exterior.coords]
        # Update the feature geometry with the transformed UTM coordinates
        feat["geometry"] = shape({"type": "Polygon", "coordinates": [coords]}).__geo_interface__
        # Add the transformed feature to the list
        feats.append(feat)

    # Create and return a GeoDataFrame from the transformed features using the UTM CRS
    return gpd.GeoDataFrame.from_features(feats, crs=utm_crs)


class OccupancyEvaluator:
    """
    Evaluates agent positions and occupancy within predefined zones for a specific roundabout scenario..

    Args:
        roundabout_scenario (str): Identifier or name of the roundabout scenario to be evaluated.
        radius (float): Scaling factor used to convert normalized coordinates to metric values.
        center_point (Tuple[float, float]): UTM coordinates (x, y) used as the origin for normalization.
    """

    def __init__(self, roundabout_scenario: str, radius: float, center_point: Tuple[float, float]) -> None:
        self.roundabout_scenario = roundabout_scenario
        self.radius = radius
        self.center_point = center_point
        self.data_entries: List[list] = []

        # Load and prepare polygon
        self._veh_entry_poly = transform_geojson_to_utm(os.path.join(self.roundabout_scenario, 'polygons', 'veh_entry_polygon.json'))


    def evaluate_occupancy(self, target_tensor: torch.Tensor, output_tensor: torch.Tensor, threshold: float
    ) -> Tuple[Dict[int, Dict[str, Dict[str, int]]], Dict[str, Dict[str, int]]]:
        """
        Evaluates zone occupancy by comparing target and predicted logits.

        For each sample in the batch, this function computes true positives (tp), false positives (fp),
        false negatives (fn), and true negatives (tn) based on predicted and target logits.

        Args:
            target_tensor (torch.Tensor): Ground truth occupancy tensor of shape (batch_size).
            output_tensor (torch.Tensor): Predicted output tensor of the same shape.

        Returns:
            sample_results (Dict): Dictionary with per-sample occupancy metrics.
            batch_results (Dict): Aggregated occupancy metrics across all valid samples.
        """

        sample_results = {}
        batch_size = output_tensor.size(0)

        # Initialize total metric counts for both classes
        total_metrics = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

        for sample_idx in range(batch_size):
            sample_metrics = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

            target_sample = target_tensor[sample_idx]
            output_sample = (output_tensor[sample_idx] >= threshold).to(torch.int)

            # Compute TP/FP/FN/TN
            sample_metrics["tp"] = int(((output_sample == 1) & (target_sample == 1)).sum())
            sample_metrics["fp"] = int(((output_sample == 1) & (target_sample == 0)).sum())
            sample_metrics["fn"] = int(((output_sample == 0) & (target_sample == 1)).sum())
            sample_metrics["tn"] = int(((output_sample == 0) & (target_sample == 0)).sum())

            # Store per-sample metrics
            sample_results[sample_idx] = sample_metrics

            # Accumulate batch metrics
            for key in total_metrics:
                total_metrics[key] += sample_metrics[key]

        batch_results = total_metrics

        return sample_results, batch_results


    def collect_batch_occupancy(
            self,
            batch_timestep_start: int,
            input_tensor,
            output_probs_batch,
            polygon_zone
    ):
        """
        Saves input occupancy and occupancy prediction results across batches and horizons.
        """
        B, H = output_probs_batch.shape

        if not hasattr(self, "occupancy_results"):
            self.occupancy_results = {}  # Initialize results

        for b in range(B):
            timestep = batch_timestep_start + b

            input_sample = input_tensor[b]
            mask = (input_sample[:, 7] >= 2)  # Valid cars

            if not mask.any():
                input_occ_bin = 0
            else:
                # Get zone binary for current time step (from input)
                input_valid = input_sample[mask]
                pos_input = self._renormalize_positions(input_valid)
                input_occ_bin = 1 if self.is_in_polygon(pos_input, polygon_zone) else 0

            # Get prediction over 5s horizon for current time step
            pred_occ = {f"t+{h + 1}": float(output_probs_batch[b, h]) for h in range(H)}

            # Save current occupancy and prediction for current time step
            self.occupancy_results[f"timestep_{timestep}"] = {
                "input": input_occ_bin,
                "predictions": pred_occ
            }


    def _renormalize_positions(self, data: torch.Tensor) -> torch.Tensor:
        """
        Helper function to renormalize positions.

        Args:
            data (torch.Tensor): A tensor containing position data.

        Returns:
            torch.Tensor: Reprojected positions in UTM coordinates.
        """
        x = data[:, 0] * self.radius + self.center_point[0]
        y = data[:, 1] * self.radius + self.center_point[1]
        return torch.stack((x, y), dim=-1)


    def is_in_polygon(
            self,
            positions: List[Tuple[float, float]],
            polygons: gpd.GeoDataFrame
    ) -> bool:
        """
        Returns True if at least one position lies inside the polygon(s).
        """

        # safety: ensure correct geometry access
        geometries = polygons.geometry.values

        for pos in positions:
            point = Point(float(pos[0]), float(pos[1]))
            for poly in geometries:
                if poly.contains(point):
                    return True
        return False


if __name__ == "__main__":
    raise NotImplementedError("This script is not intended to be run directly.")


