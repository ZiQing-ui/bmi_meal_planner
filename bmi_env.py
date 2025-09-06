import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import A2C
import gymnasium as gym
from gymnasium.spaces import Discrete, Box

# ---------------------------
# BMIDietEnv
# ---------------------------
class BMIDietEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, target_bmi=22.0, max_steps=50, seed=None):
        super().__init__()
        self.diets = ["Low-calorie", "Low-carb", "High-calorie", "Balanced"]
        self.n_actions = len(self.diets)
        self.target_bmi = target_bmi
        self.max_steps = max_steps
        self.action_space = Discrete(self.n_actions)
        self.observation_space = Box(low=0, high=300, shape=(4,), dtype=np.float32)
        self._rng = np.random.default_rng(seed)

        # Realistic meals for each diet type
        self.diet_plans = {
            "Low-calorie": ["Salad", "Grilled Chicken", "Vegetable Soup"],
            "Low-carb": ["Eggs", "Avocado", "Grilled Fish"],
            "High-calorie": ["Rice", "Peanut Butter", "Steak", "Pasta"],
            "Balanced": ["Chicken, Rice, Veggies, Fruit"]
        }

    def reset(self, start_bmi=25.0, target_bmi=None, age=30, height=1.7, weight=None, gender=0, seed=None, options=None):
        super().reset(seed=seed, options=options)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.steps = 0
        self.bmi = start_bmi
        self.target_bmi = target_bmi if target_bmi else self.target_bmi
        self.height = height
        self.weight = weight if weight else self.bmi * (self.height ** 2)
        self.gender = gender
        self.prev_bmi = self.bmi
        return self._get_obs(), {}

    def _get_obs(self):
        return np.array([self.bmi, self.weight, self.target_bmi, self.bmi - self.target_bmi], dtype=np.float32)

    def step(self, action):
        self.steps += 1
        diet_effect = [-0.3, -0.1, 0.3, 0.0]
        noise = float(self._rng.normal(0, 0.1))
        bmi_change = diet_effect[action] + noise
        self.bmi = float(np.clip(self.bmi + bmi_change, 5.0, 50.0))
        self.weight = float(self.bmi * (self.height ** 2))

        prev_diff = abs(self.prev_bmi - self.target_bmi)
        curr_diff = abs(self.bmi - self.target_bmi)
        reward = prev_diff - curr_diff
        if curr_diff < 0.5:
            reward += 20.0

        self.prev_bmi = self.bmi
        terminated = curr_diff < 0.5
        truncated = self.steps >= self.max_steps
        return self._get_obs(), float(reward), bool(terminated), bool(truncated), {}

    def render(self, action=None):
        if action is not None:
            diet_name = self.diets[action]
            meals = ", ".join(self.diet_plans[diet_name])
            return self.bmi, self.weight, diet_name, meals
        return self.bmi, self.weight