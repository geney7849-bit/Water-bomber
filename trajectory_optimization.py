import amigo as am
from amigo.interp import BSpline
import numpy as np
import argparse
import matplotlib.pyplot as plt

# Problem parameters
num_time_steps = 40
cruise_altitude = 1500.0
target_range = 20000.0
mass_empty = 15182.0
mass_payload = 6137.0


class BomberDynamics(am.TrajectoryComponent):
    def __init__(self, num_time_steps, scaling):
        super().__init__(
            num_time_steps,
            state_size=5,
            aux_inputs=[{"name": "alpha"}, {"name": "thrust"}],
        )

        self.scaling = scaling

        self.add_constant("rho", value=1.225)
        self.add_constant("g", value=9.81)
        self.add_constant("S", value=100.0)
        self.add_constant("CL0", value=0.1)
        self.add_constant("CL_alpha", value=5.0)
        self.add_constant("CD0", value=0.02)

        AR = 28.6**2 / 100.0
        self.add_constant("K", value=1.0 / (np.pi * 0.8 * AR))
        self.add_constant("tsfc", value=3.0e-5)
        self.add_constant("mass_empty", value=mass_empty)
        self.add_constant("mass_payload", value=mass_payload)

    def dynamics(self, q, alpha, thrust):
        rho = self.constants["rho"]
        g = self.constants["g"]
        S = self.constants["S"]
        CL0 = self.constants["CL0"]
        CL_alpha = self.constants["CL_alpha"]
        CD0 = self.constants["CD0"]
        K = self.constants["K"]
        tsfc = self.constants["tsfc"]
        m_empty = self.constants["mass_empty"]
        m_payload = self.constants["mass_payload"]

        # Un-scale to physical units
        u = self.scaling["velocity"] * q[2]
        v = self.scaling["velocity"] * q[3]
        m_fuel = self.scaling["mass"] * q[4]
        alpha = self.scaling["angle"] * alpha
        thrust = self.scaling["thrust"] * thrust

        mass = m_empty - m_fuel

        # Smoothed speed so derivative stays finite near zero velocity
        V = (u**2 + v**2 + 1.0) ** 0.5
        sin_gamma = v / V
        cos_gamma = u / V

        sin_theta = sin_gamma * am.cos(alpha) + cos_gamma * am.sin(alpha)
        cos_theta = cos_gamma * am.cos(alpha) - sin_gamma * am.sin(alpha)

        q0 = 0.5 * rho * V**2
        CL_actual = CL0 + CL_alpha * alpha
        CD_actual = CD0 + K * CL_actual**2

        base_drag = q0 * S * 0.05
        lift = q0 * S * CL_actual
        drag = q0 * S * CD_actual + base_drag

        qdot = [
            u / self.scaling["distance"],
            v / self.scaling["distance"],
            (thrust * cos_theta - drag * cos_gamma - lift * sin_gamma)
            / (mass * self.scaling["velocity"]),
            (thrust * sin_theta + lift * cos_gamma - drag * sin_gamma - mass * g)
            / (mass * self.scaling["velocity"]),
            (tsfc * thrust) / self.scaling["mass"],
        ]
        return qdot

class CruiseDynamics(am.TrajectoryComponent):
    def __init__(self, num_time_steps, scaling):
        super().__init__(
            num_time_steps,
            state_size=5,
            aux_inputs=[{"name": "alpha"}, {"name": "thrust"}],
        )

        self.scaling = scaling

        self.add_constant("rho", value=1.225)
        self.add_constant("g", value=9.81)
        self.add_constant("S", value=100.0)
        self.add_constant("CL0", value=0.1)
        self.add_constant("CL_alpha", value=5.0)
        self.add_constant("CD0", value=0.02)

        AR = 28.6**2 / 100.0
        self.add_constant("K", value=1.0 / (np.pi * 0.8 * AR))
        self.add_constant("tsfc", value=3.0e-5)
        self.add_constant("mass_empty", value=mass_empty)

    def dynamics(self, q, alpha, thrust):
        rho = self.constants["rho"]
        g = self.constants["g"]
        S = self.constants["S"]
        CL0 = self.constants["CL0"]
        CL_alpha = self.constants["CL_alpha"]
        CD0 = self.constants["CD0"]
        K = self.constants["K"]
        tsfc = self.constants["tsfc"]
        m_empty = self.constants["mass_empty"]

        # Un-scale to physical units
        u = self.scaling["velocity"] * q[2]
        v = self.scaling["velocity"] * q[3]
        m_fuel = self.scaling["mass"] * q[4]
        alpha = self.scaling["angle"] * alpha
        thrust = self.scaling["thrust"] * thrust

        mass = m_empty - m_fuel

        # Smoothed speed so derivative stays finite near zero velocity
        V = (u**2 + v**2 + 1.0) ** 0.5
        sin_gamma = v / V
        cos_gamma = u / V

        sin_theta = sin_gamma * am.cos(alpha) + cos_gamma * am.sin(alpha)
        cos_theta = cos_gamma * am.cos(alpha) - sin_gamma * am.sin(alpha)

        q0 = 0.5 * rho * V**2
        CL_actual = CL0 + CL_alpha * alpha
        CD_actual = CD0 + K * CL_actual**2

        base_drag = q0 * S * 0.05
        lift = q0 * S * CL_actual
        drag = q0 * S * CD_actual + base_drag

        qdot = [
            u / self.scaling["distance"],
            v / self.scaling["distance"],
            (thrust * cos_theta - drag * cos_gamma - lift * sin_gamma)
            / (mass * self.scaling["velocity"]),
            (thrust * sin_theta + lift * cos_gamma - drag * sin_gamma - mass * g)
            / (mass * self.scaling["velocity"]),
            (tsfc * thrust) / self.scaling["mass"],
        ]
        return qdot


class climb(am.Component):
    def __init__(self, scaling, target_altitude):
        super().__init__()
        self.scaling = scaling
        self.add_constant("h_target", value=target_altitude)
        self.add_input("q", shape=5)
        self.add_constraint("res", shape=2)

    def compute(self):
        h_target = self.constants["h_target"]
        q = self.inputs["q"]
        self.constraints["res"] = [
            q[1] - h_target / self.scaling["distance"],
            q[3],
        ]


class CruiseEnd(am.Component):
    def __init__(self, scaling):
        super().__init__()
        self.scaling = scaling
        self.add_constant("h_target", value=cruise_altitude)
        self.add_constant("x_target", value=target_range)
        self.add_input("q", shape=5)
        self.add_constraint("res", shape=3)

    def compute(self):
        q = self.inputs["q"]
        self.constraints["res"] = [
            q[0] - self.constants["x_target"] / self.scaling["distance"],
            q[1] - self.constants["h_target"] / self.scaling["distance"],
            q[3],
        ]


class InitialConditions(am.Component):
    def __init__(self, scaling):
        super().__init__()
        self.scaling = scaling
        self.add_input("q", shape=5)
        self.add_constraint("res", shape=5)

    def compute(self):
        x0, y0, u0, v0, m_fuel0 = 0.0, 0.0, 100.0, 0.0, 0.0
        q = self.inputs["q"]
        self.constraints["res"] = [
            q[0] - x0 / self.scaling["distance"],
            q[1] - y0 / self.scaling["distance"],
            q[2] - u0 / self.scaling["velocity"],
            q[3] - v0 / self.scaling["velocity"],
            q[4] - m_fuel0 / self.scaling["mass"],
        ]


class Objective(am.Component):
    def __init__(self):
        super().__init__()
        self.add_input("m_fuel_final", label="final fuel burned")
        self.add_objective("obj")

    def compute(self):
        self.objective["obj"] = self.inputs["m_fuel_final"]


def plot_results(
    t_climb,
    q_climb,
    alpha_climb,
    thrust_climb,
    t_cruise,
    q_cruise,
    alpha_cruise,
    thrust_cruise,
    scaling,
    mass_empty=15182.0,
    mass_payload=6137.0,
):
    tf_climb = t_climb[-1]

    t = np.concatenate([t_climb, tf_climb + t_cruise])
    q = np.vstack([q_climb, q_cruise])
    alpha = np.concatenate([alpha_climb, alpha_cruise])
    thrust = np.concatenate([thrust_climb, thrust_cruise])

    x_km = (q[:, 0] * scaling["distance"]) / 1000.0
    y_m = q[:, 1] * scaling["distance"]
    x_split_km = (q_climb[-1, 0] * scaling["distance"]) / 1000.0

    # Keep both endpoints at tf_climb so the payload drop renders as a vertical step
    mass_climb = (mass_empty + mass_payload) - q_climb[:, 4] * scaling["mass"]
    mass_cruise = mass_empty - q_cruise[:, 4] * scaling["mass"]
    mass_total = np.concatenate([mass_climb, mass_cruise])

    alpha_deg = np.degrees(alpha * scaling["angle"])
    thrust_kn = (thrust * scaling["thrust"]) / 1000.0

    fig, axes = plt.subplots(3, 2, figsize=(12, 10))

    axes[0, 0].plot(x_km, y_m)
    axes[0, 0].axvline(x_split_km, color="k", linestyle="--", alpha=0.5)
    axes[0, 0].set_xlabel("Downrange (km)")
    axes[0, 0].set_ylabel("Altitude (m)")
    axes[0, 0].set_title("Climb and Cruise Flight Path")
    axes[0, 0].grid(True)

    axes[0, 1].plot(t, y_m)
    axes[0, 1].axvline(tf_climb, color="k", linestyle="--", alpha=0.5)
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Altitude (m)")
    axes[0, 1].set_title("Altitude vs. Time")
    axes[0, 1].grid(True)

    axes[1, 0].plot(t, mass_total)
    axes[1, 0].axvline(tf_climb, color="k", linestyle="--", alpha=0.5)
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Total Aircraft Mass (kg)")
    axes[1, 0].set_title("Aircraft Mass Decrease")
    axes[1, 0].ticklabel_format(style="plain", useOffset=False, axis="y")
    axes[1, 0].grid(True)

    axes[1, 1].plot(t, thrust_kn)
    axes[1, 1].axvline(tf_climb, color="k", linestyle="--", alpha=0.5)
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Thrust (kN)")
    axes[1, 1].set_title("Engine Thrust")
    axes[1, 1].grid(True)

    axes[2, 0].plot(t, alpha_deg)
    axes[2, 0].axvline(tf_climb, color="k", linestyle="--", alpha=0.5)
    axes[2, 0].set_xlabel("Time (s)")
    axes[2, 0].set_ylabel("Angle of Attack (deg)")
    axes[2, 0].set_title("Angle of Attack")
    axes[2, 0].grid(True)

    fig.delaxes(axes[2, 1])

    plt.tight_layout()
    plt.savefig("water_bomber_climb_cruise_results.png", dpi=300, bbox_inches="tight")
    plt.show()


# Command line argument parsing
parser = argparse.ArgumentParser()
parser.add_argument(
    "--build", dest="build", action="store_true", default=False, help="Enable building"
)
args = parser.parse_args()

# Set the scaling
scaling = {
    "velocity": 100.0,
    "distance": 1000.0,
    "mass": 1000.0,
    "angle": 1.0,
    "time": 1.0,
    "thrust": 1e4,
}

# Create component instances
bd_climb = BomberDynamics(num_time_steps=num_time_steps, scaling=scaling)
bd_cruise = CruiseDynamics(num_time_steps=num_time_steps, scaling=scaling)
obj = Objective()
ic = InitialConditions(scaling)
top_of_climb = climb(scaling, cruise_altitude)
cruise_end = CruiseEnd(scaling)

traj_climb = am.TrajectoryModel(bd_climb)
traj_cruise = am.TrajectoryModel(bd_cruise)

# Number of B-spline control points
nctrl = 10

bspline_alpha = BSpline(
    input_name="x",
    output_name="alpha",
    num_interp_points=(num_time_steps + 1),
    num_ctrl_points=nctrl,
)
bspline_thrust = BSpline(
    input_name="x",
    output_name="thrust",
    num_interp_points=(num_time_steps + 1),
    num_ctrl_points=nctrl,
)
bspline_cruise_alpha = BSpline(
    input_name="x",
    output_name="alpha",
    num_interp_points=(num_time_steps + 1),
    num_ctrl_points=nctrl,
)
bspline_cruise_thrust = BSpline(
    input_name="x",
    output_name="thrust",
    num_interp_points=(num_time_steps + 1),
    num_ctrl_points=nctrl,
)

# Create the model
module_name = "water_bomber"
model = am.Model(module_name)

model.add_model("bspline_alpha", bspline_alpha.create_model())
model.add_model("bspline_thrust", bspline_thrust.create_model())
model.add_model("bspline_cruise_alpha", bspline_cruise_alpha.create_model())
model.add_model("bspline_cruise_thrust", bspline_cruise_thrust.create_model())
model.add_component("obj", 1, obj)
model.add_component("ic", 1, ic)
model.add_component("top_of_climb", 1, top_of_climb)
model.add_component("cruise_end", 1, cruise_end)
model.add_model("traj_climb", traj_climb.create_model())
model.add_model("traj_cruise", traj_cruise.create_model())

# Link B-spline outputs to trajectory controls
model.link("traj_climb.source.alpha", "bspline_alpha.interp_values.alpha")
model.link("traj_climb.source.thrust", "bspline_thrust.interp_values.thrust")
model.link("traj_cruise.source.alpha", "bspline_cruise_alpha.interp_values.alpha")
model.link("traj_cruise.source.thrust", "bspline_cruise_thrust.interp_values.thrust")

# Tie all integration intervals inside each phase to one shared duration
model.link("traj_climb.kernel.tf[1:]", "traj_climb.kernel.tf[0]")
model.link("traj_cruise.kernel.tf[1:]", "traj_cruise.kernel.tf[0]")

# Link boundary conditions, phase continuity, and objective
traj_climb.link_boundary_conditions(model, "traj_climb", "ic", "top_of_climb")
model.link(f"traj_climb.source.q[{num_time_steps}, :]", "traj_cruise.source.q[0, :]")
traj_cruise.link_boundary_conditions(model, "traj_cruise", None, "cruise_end")
model.link(f"traj_cruise.source.q[{num_time_steps}, 4]", "obj.m_fuel_final[0]")

if args.build:
    model.build_module()

model.initialize()

print(f"Num variables:              {model.num_variables}")
print(f"Num constraints:            {model.num_constraints}")

# Modify the problem's internal initial point and bound vectors directly
x_init = model.get_initial_point()
lower = model.get_lower()
upper = model.get_upper()

x_init[:] = 0.0

t_norm = np.linspace(0.0, 1.0, num_time_steps + 1)

# Climb initial guess
tf_guess = 80.0
x_climb_end = 100.0 * tf_guess
fuel_climb_end = 200.0

x_init["traj_climb.kernel.tf"] = tf_guess / scaling["time"]
x_init["traj_climb.source.q[:, 0]"] = (x_climb_end * t_norm) / scaling["distance"]
x_init["traj_climb.source.q[:, 1]"] = (cruise_altitude * t_norm) / scaling["distance"]
x_init["traj_climb.source.q[:, 2]"] = 100.0 / scaling["velocity"]
x_init["traj_climb.source.q[:, 3]"] = (18.75 * np.sin(np.pi * t_norm)) / scaling[
    "velocity"
]
x_init["traj_climb.source.q[:, 4]"] = (fuel_climb_end * t_norm) / scaling["mass"]

x_init["bspline_alpha.control_points.x"] = 0.055 / scaling["angle"]
x_init["traj_climb.source.alpha"] = 0.055 / scaling["angle"]
x_init["bspline_thrust.control_points.x"] = 75e3 / scaling["thrust"]
x_init["traj_climb.source.thrust"] = 75e3 / scaling["thrust"]

# Cruise initial guess matched to climb end at node 0
tf_cruise_guess = (target_range - x_climb_end) / 100.0
fuel_cruise_burn = 150.0

x_init["traj_cruise.kernel.tf"] = tf_cruise_guess / scaling["time"]
x_init["traj_cruise.source.q[:, 0]"] = (
    x_climb_end + (target_range - x_climb_end) * t_norm
) / scaling["distance"]
x_init["traj_cruise.source.q[:, 1]"] = cruise_altitude / scaling["distance"]
x_init["traj_cruise.source.q[:, 2]"] = 100.0 / scaling["velocity"]
x_init["traj_cruise.source.q[:, 3]"] = 0.0
x_init["traj_cruise.source.q[:, 4]"] = (
    fuel_climb_end + fuel_cruise_burn * t_norm
) / scaling["mass"]

x_init["bspline_cruise_alpha.control_points.x"] = 0.05 / scaling["angle"]
x_init["traj_cruise.source.alpha"] = 0.05 / scaling["angle"]
x_init["bspline_cruise_thrust.control_points.x"] = 30e3 / scaling["thrust"]
x_init["traj_cruise.source.thrust"] = 30e3 / scaling["thrust"]

# Climb bounds
lower["traj_climb.kernel.tf"] = 5.0 / scaling["time"]
upper["traj_climb.kernel.tf"] = 1000.0 / scaling["time"]

lower["traj_climb.source.q[:, 1]"] = -10.0 / scaling["distance"]
upper["traj_climb.source.q[:, 1]"] = 10000.0 / scaling["distance"]
lower["traj_climb.source.q[:, 2]"] = 30.0 / scaling["velocity"]
upper["traj_climb.source.q[:, 2]"] = 250.0 / scaling["velocity"]
lower["traj_climb.source.q[:, 4]"] = -10.0 / scaling["mass"]
upper["traj_climb.source.q[:, 4]"] = 6137.0 / scaling["mass"]

lower["bspline_alpha.control_points.x"] = -0.25 / scaling["angle"]
upper["bspline_alpha.control_points.x"] = 0.30 / scaling["angle"]
lower["bspline_thrust.control_points.x"] = 0.0
upper["bspline_thrust.control_points.x"] = 1.0e5 / scaling["thrust"]

# Cruise bounds
lower["traj_cruise.kernel.tf"] = 5.0 / scaling["time"]
upper["traj_cruise.kernel.tf"] = 2000.0 / scaling["time"]

lower["traj_cruise.source.q[:, 1]"] = (cruise_altitude - 50.0) / scaling["distance"]
upper["traj_cruise.source.q[:, 1]"] = (cruise_altitude + 50.0) / scaling["distance"]
lower["traj_cruise.source.q[:, 2]"] = 30.0 / scaling["velocity"]
upper["traj_cruise.source.q[:, 2]"] = 250.0 / scaling["velocity"]
lower["traj_cruise.source.q[:, 4]"] = -10.0 / scaling["mass"]
upper["traj_cruise.source.q[:, 4]"] = 6137.0 / scaling["mass"]

lower["bspline_cruise_alpha.control_points.x"] = -0.25 / scaling["angle"]
upper["bspline_cruise_alpha.control_points.x"] = 0.30 / scaling["angle"]
lower["bspline_cruise_thrust.control_points.x"] = 0.0
upper["bspline_cruise_thrust.control_points.x"] = 1.0e5 / scaling["thrust"]

# Allocate output vector and run optimizer
x = model.create_vector()
opt = am.Optimizer(model, x)
data = opt.optimize(
    {
        "initial_barrier_param": 1.0,
        "monotone_barrier_fraction": 0.25,
        "barrier_strategy": "monotone",
        "convergence_tolerance": 1e-8,
        "max_line_search_iterations": 5,
        "max_iterations": 1000,
        "init_affine_step_multipliers": False,
    }
)

print("Converged:", data["converged"])

# Extract physical results
tf_climb = float(x["traj_climb.kernel.tf"][0]) * scaling["time"]
tf_cruise = float(x["traj_cruise.kernel.tf"][0]) * scaling["time"]

q_climb = x["traj_climb.source.q"]
q_cruise = x["traj_cruise.source.q"]
alpha_climb = x["traj_climb.source.alpha"]
thrust_climb = x["traj_climb.source.thrust"]
alpha_cruise = x["traj_cruise.source.alpha"]
thrust_cruise = x["traj_cruise.source.thrust"]

range_climb = float(q_climb[num_time_steps, 0]) * scaling["distance"]
range_final = float(q_cruise[num_time_steps, 0]) * scaling["distance"]
alt_final = float(q_cruise[num_time_steps, 1]) * scaling["distance"]
fuel_climb = float(q_climb[num_time_steps, 4]) * scaling["mass"]
fuel_total = float(q_cruise[num_time_steps, 4]) * scaling["mass"]

if not data["converged"]:
    print("WARNING: solve did not converge. The values below are NOT a valid solution.")

print("\nOptimization Results:")
print(f"Climb time:     {tf_climb:.2f} s")
print(f"Climb range:    {range_climb:.2f} m")
print(f"Climb fuel:     {fuel_climb:.2f} kg")
print(f"Cruise time:    {tf_cruise:.2f} s")
print(f"Total time:     {tf_climb + tf_cruise:.2f} s")
print(f"Total fuel:     {fuel_total:.2f} kg")
print(f"Final altitude: {alt_final:.2f} m")
print(f"Final range:    {range_final:.2f} m")

t_climb = np.linspace(0.0, tf_climb, num_time_steps + 1)
t_cruise = np.linspace(0.0, tf_cruise, num_time_steps + 1)

plot_results(
    t_climb,
    q_climb,
    alpha_climb,
    thrust_climb,
    t_cruise,
    q_cruise,
    alpha_cruise,
    thrust_cruise,
    scaling,
    mass_empty,
    mass_payload,
)
