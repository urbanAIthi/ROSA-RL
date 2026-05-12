import json
import os
import geopandas as gpd
import pyproj
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Union, Any, Set
from shapely.geometry import Point, shape
from shapely.geometry import Point
import geopandas as gpd
from shapely.geometry.base import BaseGeometry
from typing import Iterable, Set

from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry
import geopandas as gpd
from typing import Iterable, Set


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

        # Load and prepare polygons for the zones
        self._veh_polys = transform_geojson_to_utm(os.path.join(self.roundabout_scenario, 'polygons', 'veh_polygons.json'))
        self._vru_polys = transform_geojson_to_utm(os.path.join(self.roundabout_scenario, 'polygons', 'vru_polygons.json'))
        self._veh_entry_poly = transform_geojson_to_utm(os.path.join(self.roundabout_scenario, 'polygons', 'veh_entry_polygon.json'))


    def evaluate_occupancy_agentwise(
            self,
            target_tensor: torch.Tensor,
            output_tensor: torch.Tensor
    ) -> Tuple[Dict[int, Dict[str, int]], Dict[str, int]]:
        """
        Agent-wise occupancy evaluation for a single zone and a single entity (Vehicle).
        Each agent contributes one TP / FP / FN / TN.

        Args:
            target_tensor (torch.Tensor): (B, A, F)
            output_tensor (torch.Tensor): (B, A, F)

        Returns:
            sample_results: per-sample agent-wise metrics
            batch_results: aggregated metrics
        """

        sample_results = {}
        batch_size = output_tensor.size(0)

        total_metrics = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

        polygon = self._veh_entry_poly  # single polygon

        for sample_idx in range(batch_size):
            sample_metrics = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

            target_sample = target_tensor[sample_idx]
            output_sample = output_tensor[sample_idx]

            # valid vehicle agents
            mask = (target_sample[:, 0] == 1) & (target_sample[:, 8] >= 2)
            if not mask.any():
                sample_results[sample_idx] = sample_metrics
                continue

            target_valid = target_sample[mask]
            output_valid = output_sample[mask].float()

            pos_target = self._renormalize_positions(target_valid)
            pos_output = self._renormalize_positions(output_valid)

            # agent-wise zone check
            for agent_idx in range(pos_target.shape[0]):
                target_occ = self.is_in_polygon(pos_target, polygon)
                output_occ = self.is_in_polygon(pos_output, polygon)

                if target_occ and output_occ:
                    key = "tp"
                elif not target_occ and output_occ:
                    key = "fp"
                elif target_occ and not output_occ:
                    key = "fn"
                else:
                    key = "tn"

                sample_metrics[key] += 1

            sample_results[sample_idx] = sample_metrics

            for k in total_metrics:
                total_metrics[k] += sample_metrics[k]

        return sample_results, total_metrics


    def evaluate_occupancy_zonewise(
            self,
            target_tensor: torch.Tensor,
            output_tensor: torch.Tensor
    ) -> Tuple[Dict[int, Dict[str, int]], Dict[str, int]]:
        """
        Evaluates occupancy for a single zone per sample.
        A zone is occupied if at least one valid agent occupies it.

        Args:
            target_tensor (torch.Tensor): (B, A, F)
            output_tensor (torch.Tensor): (B, A, F)

        Returns:
            sample_results: per-sample occupancy metrics
            batch_results: aggregated metrics
        """

        batch_size = output_tensor.size(0)
        sample_results = {}
        total_metrics = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        polygon = self._veh_entry_poly  # single polygon

        for sample_idx in range(batch_size):
            sample_metrics = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

            target_sample = target_tensor[sample_idx]
            output_sample = output_tensor[sample_idx]

            # valid vehicle agents
            mask = (target_sample[:, 0] == 1) & (target_sample[:, 8] >= 2)

            if not mask.any():
                # no vehicles → zone unoccupied in GT and prediction
                sample_metrics["tn"] = 1
            else:
                target_valid = target_sample[mask]
                output_valid = output_sample[mask].float()

                pos_target = self._renormalize_positions(target_valid)
                pos_output = self._renormalize_positions(output_valid)

                target_occ = self.is_in_polygon(pos_target, polygon)
                output_occ = self.is_in_polygon(pos_output, polygon)

                if target_occ and output_occ:
                    sample_metrics["tp"] = 1
                elif not target_occ and output_occ:
                    sample_metrics["fp"] = 1
                elif target_occ and not output_occ:
                    sample_metrics["fn"] = 1
                else:
                    sample_metrics["tn"] = 1

            sample_results[sample_idx] = sample_metrics

            for k in total_metrics:
                total_metrics[k] += sample_metrics[k]

        return sample_results, total_metrics

    def collect_batch_occupancy(
            self,
            batch_timestep_start: int,
            input_tensor,
            predictions,
            polygon_zone
    ):
        """
        Saves input occupancy and occupancy prediction results across batches and horizons.
        """
        B = input_tensor.shape[0]
        H = len(predictions)

        if not hasattr(self, "occupancy_results"):
            self.occupancy_results = {}

        # Stack predictions
        pred_tensor = torch.stack(predictions, dim=1)  # (B, H, A, F)

        for b in range(B):
            timestep = batch_timestep_start + b
            input_sample = input_tensor[b]
            mask = (input_sample[:, 8] >= 2)

            # Input Occupancy
            if not mask.any():
                input_occ_bin = 0
            else:
                input_valid = input_sample[mask]
                pos_input = self._renormalize_positions(input_valid)
                input_occ_bin = 1 if self.is_in_polygon(pos_input, polygon_zone) else 0

            # Predicted Occupancy across horizon
            pred_occ_dict = {}
            for h in range(H):
                pred_sample = pred_tensor[b, h]  # (A, F)
                mask_pred = (pred_sample[:, 8] >= 2)

                if not mask.any():
                    pred_occ_bin = 0
                else:
                    pred_valid = pred_sample[mask_pred].float()
                    pos_pred = self._renormalize_positions(pred_valid)
                    pred_occ_bin = 1 if self.is_in_polygon(pos_pred, polygon_zone) else 0

                pred_occ_dict[f"t+{h + 1}"] = pred_occ_bin

            self.occupancy_results[f"timestep_{timestep}"] = {
                "input": input_occ_bin,
                "predictions": pred_occ_dict
            }


    def evaluate_entry(self, target_tensor: torch.Tensor, output_tensor: torch.Tensor, batch_idx: int) -> List[List[Any]]:
        """
        Evaluates whether any vehicles or VRUs block a specific roundabout entry, i.e., enter a specific polygon zone.

        For each sample in the batch, this function checks if the target or predicted positions
        of entities (vehicles or VRUs) are inside predefined entry polygons. The results are stored
        as "r" (red: in polygon) or "g" (green: not in polygon).

        Args:
            target_tensor (torch.Tensor): Ground truth tensor of shape (batch_size, max_agents, num_features).
            output_tensor (torch.Tensor): Predicted output tensor of same shape.
            batch_idx (int): Current batch index used for tracking/logging.

        Returns:
            self.data_entries (list): The updated `self.data_entries` list with appended results per sample:
            [batch_idx, sample_idx, target_vehicle_state, target_vru_state, output_vehicle_state, output_vru_state]
        """

        # Mapping of class types to corresponding polygon file and condition for selection
        polygon_files = {
            "veh": (os.path.join(self.roundabout_scenario, 'polygons', 'veh_entry_polygon.json'), lambda x: x >= 2),
            "vru": (os.path.join(self.roundabout_scenario, 'polygons', 'vru_entry_polygon.json'), lambda x: x <= 1)
        }

        # Load and transform polygons into UTM coordinates
        polygons = {key: transform_geojson_to_utm(file) for key, (file, _) in polygon_files.items()}

        batch_size = output_tensor.size(0)
        for sample_idx in range(batch_size):
            target_sample = target_tensor[sample_idx]
            output_sample = output_tensor[sample_idx]

            states_output = {}
            states_target = {}

            # Evaluate VRUs and Vehicles separately
            for key, (_, condition) in polygon_files.items():
                # Filter valid agents of current type
                mask = (target_sample[:, 0] == 1) & condition(target_sample[:, 8])
                if not mask.any():
                    states_output[key] = states_target[key] = 'g'
                    continue

                target_valid = target_sample[mask]
                output_valid = output_sample[mask].to(torch.float32)

                # Convert normalized positions back to original coordinates
                pos_target = self._renormalize_positions(target_valid)
                pos_output = self._renormalize_positions(output_valid)

                # Assign state based on whether any point is in polygon
                states_target[key] = 'r' if self.is_in_polygon(pos_target, polygons[key]) else 'g'
                states_output[key] = 'r' if self.is_in_polygon(pos_output, polygons[key]) else 'g'

            # Append evaluation result for current sample
            self.data_entries.append([
                batch_idx, sample_idx,
                states_target["veh"], states_target["vru"],
                states_output["veh"], states_output["vru"]
            ])

        return self.data_entries


    def _renormalize_positions(self, data: torch.Tensor) -> torch.Tensor:
        """
        Helper function to renormalize positions.

        Args:
            data (torch.Tensor): A tensor containing position data.

        Returns:
            torch.Tensor: Reprojected positions in UTM coordinates.
        """
        x = data[:, 1] * self.radius + self.center_point[0]
        y = data[:, 2] * self.radius + self.center_point[1]
        return torch.stack((x, y), dim=-1)


    def get_occupied_zones(self, positions, polygons) -> Set[int]:
        """
        Returns indices of polygons occupied by at least one position.

        polygons can be:
        - GeoDataFrame
        - GeoSeries
        - single Shapely geometry
        - list / tuple of Shapely geometries
        """

        # ---- normalize polygons to list of shapely geometries ----
        if isinstance(polygons, gpd.GeoDataFrame):
            geometries = list(polygons.geometry.values)
        elif isinstance(polygons, gpd.GeoSeries):
            geometries = list(polygons.values)
        elif isinstance(polygons, BaseGeometry):
            geometries = [polygons]
        elif isinstance(polygons, (list, tuple)):
            geometries = polygons
        else:
            raise TypeError(f"Unsupported polygon type: {type(polygons)}")

        occupied = set()

        for pos in positions:
            point = Point(float(pos[0]), float(pos[1]))

            for idx, poly in enumerate(geometries):
                # safety check (optional but very useful)
                if not isinstance(poly, BaseGeometry):
                    raise TypeError(
                        f"Expected Shapely geometry, got {type(poly)} at index {idx}"
                    )

                if poly.contains(point):
                    occupied.add(idx)

        return occupied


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


