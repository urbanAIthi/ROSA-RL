import json
import random


class ScenarioSampler:
    """
    Scenario sampler.
    """

    def __init__(self):

        # Load optimizable scenarios
        with open("optimizable_scenarios.json", 'r') as f:
            self.optimizable = json.load(f)

        self.rng = random.Random()
        self.non_optimizable = [i for i in range(1, 6700) if i not in self.optimizable]


    def sample_scenarios(self):
        """
        For each episode, choose
            - Optimizable scenario or
            - Non-optimizable scenario
        evenly distributed.
        """

        if random.random() < 0.5:  # 50/50 prob
            # Optimizable scenario
            if not self.optimizable:
                raise RuntimeError("No optimizable scenarios existing.")
            self.ad = self.rng.choice(self.optimizable)
        else:
            # Non-optimizable scenario
            if not self.non_optimizable:
                raise RuntimeError("No non-optimizable scenarios existing.")
            self.ad = self.rng.choice(self.non_optimizable)

        return self.ad


if __name__ == "__main__":
    raise NotImplementedError("This script is not intended to be run directly.")