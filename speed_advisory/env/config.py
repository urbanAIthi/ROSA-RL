from stable_baselines3 import A2C, PPO, SAC, TD3


# Define the algorithm classes currently supported
algorithm_classes = {
    "PPO": PPO,
    "SAC": SAC,
    "A2C": A2C,
    "TD3": TD3
}