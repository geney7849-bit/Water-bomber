import amigo as am
import numpy as np


class BomberDynamics(am.Component):
    def __init__(self, scaling):
        super().__init__()
        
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
        self.add_constant("tau_alpha", value=0.75)
        self.add_constant("mass_empty", value=15182.0)
        self.add_constant("mass_payload", value=6137.0)

        self.add_input("thrust", label="Engine Thrust Control")
        self.add_input("alpha_req", label="Commanded Alpha Control")
        self.add_input("q", shape=6, label="state variables")
        self.add_input("qdot", shape=6, label="state derivatives")
        self.add_constraint("res", shape=6, label="dynamics")

    def compute(self):
        rho = self.constants["rho"]
        g = self.constants["g"]
        S = self.constants["S"]
        CL0 = self.constants["CL0"]
        CL_alpha = self.constants["CL_alpha"]
        CD0 = self.constants["CD0"]
        K = self.constants["K"]
        tsfc = self.constants["tsfc"]
        tau_alpha = self.constants["tau_alpha"]
        mass_empty = self.constants["mass_empty"]
        mass_payload = self.constants["mass_payload"]

        thrust = self.inputs["thrust"]
        alpha_req = self.inputs["alpha_req"]
        q = self.inputs["q"]
        qdot = self.inputs["qdot"]

        u = self.scaling["velocity"] * q[2]
        v = self.scaling["velocity"] * q[3]
        m_fuel = self.scaling["mass"] * q[4]
        alpha = self.scaling["angle"] * q[5]

        mass = mass_empty + mass_payload - m_fuel
        
        V = (u**2 + v**2 + 1e-6)**0.5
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

        res = [
            qdot[0] - u / self.scaling["distance"],
            qdot[1] - v / self.scaling["distance"],
            qdot[2] - (thrust * cos_theta - drag * cos_gamma - lift * sin_gamma) / (mass * self.scaling["velocity"]),
            qdot[3] - (thrust * sin_theta + lift * cos_gamma - drag * sin_gamma - mass * g) / (mass * self.scaling["velocity"]),
            qdot[4] - (tsfc * thrust) / self.scaling["mass"],
            qdot[5] - ((alpha_req - alpha) / tau_alpha) / self.scaling["angle"]
        ]
        
        self.constraints["res"] = res

class TrapezoidRule(am.Component):
    def __init__(self, scaling):
        super().__init__()
        self.scaling = scaling
        
        self.add_input("tf")
        self.add_input("q1")
        self.add_input("q2")
        self.add_input("qdot1")
        self.add_input("qdot2")
        self.add_constraint("res")
    
    def compute(self):
        tf = self.inputs["tf"]
        dt = tf * self.scaling["time"] / num_time_steps

        q1, q2 = self.inputs["q1"], self.inputs["q2"]
        qdot1, qdot2 = self.inputs["qdot1"], self.inputs["qdot2"]

        self.constraints["res"] = q2 - q1 - 0.5 * dt * (qdot1 + qdot2)

class InitialConditions(am.Component):
    def __init__(self, scaling):
        super().__init__()
        self.scaling = scaling
        
        self.add_input("q", shape = 6)
        self.add_constraint("res", shape = 6)
    
    def compute(self):
        x0, y0, u0, v0, m_fuel0, alpha0 = 0.0, 0.0, 100.0, 0.0, 0.0, 0.0
        q = self.inputs["q"]
        self.constraints["res"] = [
            q[0] - x0/self.scaling["distance"],
            q[1] - y0/self.scaling["distance"],
            q[2] - u0/self.scaling["velocity"],
            q[3] - v0/self.scaling["velocity"],
            q[4] - m_fuel0/self.scaling["mass"],
            q[5] - alpha0/self.scaling["angle"]
        ]

class FinalConditions(am.Component):
    def __init__(self, scaling):
        super().__init__()
        self.scaling = scaling
        self.add_input("q", shape = 6)
        self.add_constraint("res", shape=4)

    def compute(self):
        yf, uf, vf, alphaf = 0.0, 70.0, 0.0, 0.05
        q = self.inputs["q"]
        self.constraints["res"] = [
            q[1] - yf / self.scaling["distance"],
            q[2] - uf / self.scaling["velocity"],
            q[3] - vf / self.scaling["velocity"],
            q[5] - alphaf / self.scaling["angle"],
        ]

class Waypoint(am.Component):
    def __init__(self, scaling, target_altitude):
        super().__init__()
        self.scaling = scaling
        self.add_constant("h_target", value=target_altitude)
        
        self.add_input("q", shape=6)
        self.add_constraint("res", shape=1)
        
    def compute(self):
        h_target = self.constants["h_target"]
        q = self.inputs["q"]
        self.constraints["res"] = [
            q[1] - h_target / self.scaling["distance"]
        ]

class objectiveFunction(am.Component):
    def __init__(self, scaling):
        super().__init__()
        self.add_input("x_final")
        self.add_objective("distance")

    def compute(self):
        self.objective["distance"] = -self.inputs["x_final"]

scaling = {"velocity": 100.0, "distance": 1000.0, "mass": 10000.0, "angle": 1.0, "time": 100.0}

num_time_steps = 150 
cruise_altitude = 1500.0

# 1. Create Components for 3 Phases
bd_climb = BomberDynamics(scaling)
trap_climb = TrapezoidRule(scaling)

bd_cruise = BomberDynamics(scaling)
trap_cruise = TrapezoidRule(scaling)

bd_land = BomberDynamics(scaling)
trap_land = TrapezoidRule(scaling)

# Create Boundaries
ic = InitialConditions(scaling)
top_of_climb = Waypoint(scaling, cruise_altitude)
top_of_descent = Waypoint(scaling, cruise_altitude)
fc = FinalConditions(scaling)
obj = objectiveFunction(scaling)

model = am.Model("water_bomber")

# 2. Add Components to Board
model.add_component("bd_climb", num_time_steps + 1, bd_climb)
model.add_component("trap_climb", 6 * num_time_steps, trap_climb)

model.add_component("bd_cruise", num_time_steps + 1, bd_cruise)
model.add_component("trap_cruise", 6 * num_time_steps, trap_cruise)

model.add_component("bd_land", num_time_steps + 1, bd_land)
model.add_component("trap_land", 6 * num_time_steps, trap_land)

model.add_component("ic", 1, ic)
model.add_component("top_of_climb", 1, top_of_climb)
model.add_component("top_of_descent", 1, top_of_descent)
model.add_component("fc", 1, fc)
model.add_component("obj", 1, obj)

# 3. Link Intra-Phase Dynamics
for phase, bd, trap in [("climb", "bd_climb", "trap_climb"), 
                        ("cruise", "bd_cruise", "trap_cruise"), 
                        ("land", "bd_land", "trap_land")]:
    for i in range(6):
        start, end = i * num_time_steps, (i + 1) * num_time_steps
        model.link(f"{bd}.q[:{num_time_steps}, {i}]", f"{trap}.q1[{start}:{end}]")
        model.link(f"{bd}.qdot[:-1, {i}]", f"{trap}.qdot1[{start}:{end}]")
        model.link(f"{bd}.q[1:, {i}]", f"{trap}.q2[{start}:{end}]")
        model.link(f"{bd}.qdot[1:, {i}]", f"{trap}.qdot2[{start}:{end}]")
    
    model.link(f"{trap}.tf[1:]", f"{trap}.tf[0]")

# 4. Link Inter-Phase Continuity
for i in range(6):
    model.link(f"bd_climb.q[{num_time_steps}, {i}]", f"bd_cruise.q[0, {i}]")
    model.link(f"bd_cruise.q[{num_time_steps}, {i}]", f"bd_land.q[0, {i}]")

# 5. Link Boundaries & Objective
model.link("bd_climb.q[0, :]", "ic.q[0, :]")
model.link(f"bd_climb.q[{num_time_steps}, :]", "top_of_climb.q[0, :]")
model.link(f"bd_cruise.q[{num_time_steps}, :]", "top_of_descent.q[0, :]")
model.link(f"bd_land.q[{num_time_steps}, :]", "fc.q[0, :]")
model.link(f"bd_land.q[{num_time_steps}, 0]", "obj.x_final[0]")

model.build_module()
model.initialize()

# 6. Initialize Guesses & Bounds
x = model.create_vector()
lower = model.create_vector()
upper = model.create_vector()

x["bd_climb.q"][:, 2] = 100.0 / scaling["velocity"]
x["bd_climb.thrust"][:] = 65000.0

x["bd_cruise.q"][:, 2] = 80.0 / scaling["velocity"] 
x["bd_cruise.thrust"][:] = 35000.0

x["bd_land.q"][:, 2] = 70.0 / scaling["velocity"] 
x["bd_land.thrust"][:] = 7700.0

for phase in ["bd_climb", "bd_cruise", "bd_land"]:
    lower[f"{phase}.q"][:] = -1e20
    upper[f"{phase}.q"][:] = 1e20
    lower[f"{phase}.qdot"][:] = -1e20
    upper[f"{phase}.qdot"][:] = 1e20

    lower[f"{phase}.q"][:, 0] = 0.0
    lower[f"{phase}.q"][:, 1] = -10.0 / scaling["distance"]
    lower[f"{phase}.q"][:, 4] = 0.0
    upper[f"{phase}.q"][:, 4] = 6137.0 / scaling["mass"]
    
    lower[f"{phase}.thrust"][:] = 0.0
    upper[f"{phase}.thrust"][:] = 1e20
    lower[f"{phase}.alpha_req"][:] = -np.pi / 2
    upper[f"{phase}.alpha_req"][:] = np.pi / 2

for trap in ["trap_climb", "trap_cruise", "trap_land"]:
    lower[f"{trap}.tf"][:] = 1.0 / scaling["time"]
    upper[f"{trap}.tf"][:] = 1e20
    x[f"{trap}.tf"][:] = 100.0 / scaling["time"]

# --- RUN THE OPTIMIZER ---
opt = am.Optimizer(model, x, lower=lower, upper=upper)

data = opt.optimize({
    "barrier_strategy": "monotone",
    "initial_barrier_param": 0.1,
    "max_iterations": 500,
    "convergence_tolerance": 1e-8,
    "init_least_squares_multipliers": True,
})

# --- EXTRACT RESULTS ---
tf_climb = float(x["trap_climb.tf[0]"]) * scaling["time"]
tf_cruise = float(x["trap_cruise.tf[0]"]) * scaling["time"]
tf_land = float(x["trap_land.tf[0]"]) * scaling["time"]
total_time = tf_climb + tf_cruise + tf_land

x_final_opt = float(x[f"bd_land.q[{num_time_steps}, 0]"]) * scaling["distance"]

print(f"Climb time: {tf_climb:.2f} s | Cruise time: {tf_cruise:.2f} s | Land time: {tf_land:.2f} s")
print(f"Total time: {total_time:.2f} seconds")
print(f"Optimized final distance: {x_final_opt:.2f} m")
