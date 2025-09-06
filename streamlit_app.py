import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from stable_baselines3 import A2C
import gymnasium as gym
from gymnasium.spaces import Discrete, Box
import os

# ---------------------------
# BMI Diet Environment
# ---------------------------
class BMIDietEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, target_bmi=22.0, max_steps=50, seed=None):
        super().__init__()
        self.diets = ["Low-calorie", "Low-carb", "High-calorie", "Balanced"]
        self.meals = {
            "Low-calorie": ["Salad", "Grilled Chicken", "Vegetable Soup"],
            "Low-carb": ["Eggs", "Fish", "Leafy Greens"],
            "High-calorie": ["Pizza", "Burger", "Fries"],
            "Balanced": ["Rice", "Meat", "Vegetables"]
        }
        self.n_actions = len(self.diets)
        self.target_bmi = target_bmi
        self.max_steps = max_steps
        self.action_space = Discrete(self.n_actions)
        self.observation_space = Box(low=0, high=300, shape=(4,), dtype=np.float32)
        self._rng = np.random.default_rng(seed)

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

    def render(self, action=None, mode="human"):
        diet = self.diets[action] if action is not None else "N/A"
        meals = self.meals.get(diet, [])
        return self.bmi, self.weight, diet, meals


# ---------------------------
# Helper function to load BMI images
# ---------------------------
def get_bmi_image(bmi):
    base_path = os.path.join(os.path.dirname(__file__), "bmi_images")
    if bmi < 18.5:
        return os.path.join(base_path, "bmi_underweight.png")
    elif 18.5 <= bmi < 25:
        return os.path.join(base_path, "bmi_normal.png")
    elif 25 <= bmi < 30:
        return os.path.join(base_path, "bmi_overweight.png")
    else:
        return os.path.join(base_path, "bmi_obese.png")

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("AI-Powered BMI Diet Planner (Step-by-Step)")

# Initialize session state
if "initialized" not in st.session_state:
    st.session_state.initialized = False
if "done_message_shown" not in st.session_state:
    st.session_state.done_message_shown = False

# Step 1: User inputs
if not st.session_state.initialized:
    st.session_state.start_bmi = st.number_input("Current BMI", min_value=5.0, max_value=50.0, value=25.0, step=0.1)
    st.session_state.target_bmi = st.number_input("Target BMI", min_value=5.0, max_value=50.0, value=22.0, step=0.1)
    st.session_state.height = st.number_input("Height (m)", min_value=1.0, max_value=2.5, value=1.7, step=0.01)
    st.session_state.weight = st.number_input("Weight (kg)", min_value=20.0, max_value=200.0, value=70.0, step=0.1)

    if st.button("Start Plan"):
        # Load your finetuned A2C model
        st.session_state.model = A2C.load(
            r"C:\Users\PC2\Documents\ML model\models\A2C_finetuned_curriculum"
        )

        # Initialize environment with fixed user height/weight
        st.session_state.env = BMIDietEnv(
            target_bmi=st.session_state.target_bmi,
            max_steps=50
        )
        st.session_state.obs, _ = st.session_state.env.reset(
            start_bmi=st.session_state.start_bmi,
            height=st.session_state.height,
            weight=st.session_state.weight
        )

        # Track progress
        st.session_state.days = []
        st.session_state.bmi_list = []
        st.session_state.weight_list = []
        st.session_state.diet_list = []
        st.session_state.meals_list = []
        st.session_state.initialized = True
        st.rerun()

# Step 2: Show next day
if st.session_state.initialized:
    colA, colB = st.columns([1, 1])

    with colA:
        if st.button("Next Day"):
            obs = st.session_state.obs
            model = st.session_state.model
            env = st.session_state.env

            # Predict action for today
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            bmi, w, diet, meals = env.render(action=action)

            # Store progress
            st.session_state.days.append(len(st.session_state.days) + 1)
            st.session_state.bmi_list.append(bmi)
            st.session_state.weight_list.append(w)
            st.session_state.diet_list.append(diet)
            st.session_state.meals_list.append(meals)

            # Update current observation
            st.session_state.obs = obs

            # Display today's info
            st.subheader(f"Day {len(st.session_state.days)}")
            st.write(f"BMI: {bmi:.2f}, Weight: {w:.1f} kg")
            st.write(f"Diet: {diet}")
            st.write(f"Meals: {meals}")

            if (terminated or truncated) and not st.session_state.done_message_shown:
                st.success("🎯 Target BMI reached or max steps exceeded!")
                st.session_state.done_message_shown = True

    with colB:
        if st.button("🔄 Reset Plan"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
    # ---------------------------
    # Visualization section
    # ---------------------------
    if st.session_state.days:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📈 BMI Progression")
            fig, ax = plt.subplots()
            ax.plot(st.session_state.days, st.session_state.bmi_list, marker="o")
            ax.axhline(
                y=st.session_state.target_bmi,
                color="r",
                linestyle="--",
                label="Target BMI"
            )
            ax.set_xlabel("Day")
            ax.set_ylabel("BMI")
            ax.legend()
            st.pyplot(fig)

            st.subheader("⚖️ Weight Progression")
            fig2, ax2 = plt.subplots()
            ax2.plot(st.session_state.days, st.session_state.weight_list, marker="o", color="g")
            ax2.set_xlabel("Day")
            ax2.set_ylabel("Weight (kg)")
            ax2.set_title("Weight Over Days")
            st.pyplot(fig2)

        with col2:
            st.subheader("🥗 Diet Distribution")
            if st.session_state.diet_list:
                diet_counts = Counter(st.session_state.diet_list)
                fig3, ax3 = plt.subplots()
                ax3.pie(diet_counts.values(), labels=diet_counts.keys(), autopct="%1.1f%%")
                st.pyplot(fig3)

            st.subheader("👤 Body Shape")
            if st.session_state.bmi_list:
                current_bmi = st.session_state.bmi_list[-1]
                img_path = get_bmi_image(current_bmi)
                if os.path.exists(img_path):
                    st.image(img_path, use_container_width=True, caption=f"BMI = {current_bmi:.2f}")
                else:
                    st.warning(f"Image not found: {img_path}")