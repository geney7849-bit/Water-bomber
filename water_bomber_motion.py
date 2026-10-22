import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ==========================================
# 1. ADJUSTABLE PARAMETERS
# ==========================================
# Geometric & Aerodynamic
b = 28.6      
S = 100.0     
c = 3.5       
CL0 = 0.1         
CL_alpha = 5.0    
CD0 = 0.02        
e = 0.8      
CM0 = -0.1        
CM_alpha = -0.5   
CM_de = -0.015    
alpha_stall = 15.0  

# Mass Properties
mass_payload = 6137.0               
mass_empty = 15182.0                

# Environmental
rho = 1.225      
g = 9.81         

# Mission Targets & Simulation Limits
cruise_alt = 800.0       
u_rotate = 55.0          
x_descent_1 = 20000.0    
x_drop = 55000.0       
x_descent_2 = 70000.0    
gamma_climb = np.radians(8.0)
gamma_descent = np.radians(-8.0)
R_curve = 2000.0  
t_end = 1500.0
max_time_step = 0.5
# ==========================================


class FlightSimulation:
    def __init__(self):
        self.b = b      
        self.S = S     
        self.c = c       
        self.AR = self.b**2 / self.S 
        self.CL0 = CL0         
        self.CL_alpha = CL_alpha    
        self.CD0 = CD0        
        self.e = e      
        self.K = 1.0 / (np.pi * self.e * self.AR) 
        self.CM0 = CM0        
        self.CM_alpha = CM_alpha   
        self.CM_de = CM_de    
        self.alpha_stall = alpha_stall  

        self.mass_payload = mass_payload               
        self.mass_empty = mass_empty                
        self.mass = self.mass_empty 

        self.rho = rho      
        self.g = g         
        
        self.cruise_alt = cruise_alt       
        self.u_rotate = u_rotate          
        self.x_descent_1 = x_descent_1    
        self.x_drop = x_drop       
        self.x_descent_2 = x_descent_2    
        self.gamma_climb = gamma_climb
        self.gamma_descent = gamma_descent
        self.R_curve = R_curve  

        self.phase = "ground_roll"

    def equations_of_motion(self, t, state):
        x = state[0]
        y = state[1]
        u = state[2]
        v = state[3]
        
        if u == 0.0 and v == 0.0:
            gamma = 0.0
        else:
            gamma = np.arctan2(v, u)
            
        V = np.sqrt(u**2 + v**2)
        q0 = 0.5 * self.rho * V**2 if V > 0 else 0.0
        base_drag = q0 * self.S * 0.05  

        if self.phase == "ground_roll":
            R_current = np.inf
            thrust = 60000.0
            if u >= self.u_rotate:
                self.phase = "curve_up_1"
                
        elif self.phase == "curve_up_1":
            R_current = self.R_curve
            thrust = 60000.0
            if gamma >= self.gamma_climb:
                self.phase = "climb_straight_1"
                
        elif self.phase == "climb_straight_1":
            R_current = np.inf
            thrust = self.mass * self.g * np.sin(gamma) + base_drag + 5000.0 * (65.0 - V)
            y_level_out = self.cruise_alt - self.R_curve * (1.0 - np.cos(gamma))
            if y >= y_level_out:
                self.phase = "curve_level_cruise_1"
                
        elif self.phase == "curve_level_cruise_1":
            R_current = -self.R_curve
            thrust = self.mass * self.g * np.sin(gamma) + base_drag + 5000.0 * (75.0 - V)
            if gamma <= 0.0:
                self.phase = "cruise_1"
                
        elif self.phase == "cruise_1":
            R_current = np.inf
            thrust = base_drag + 5000.0 * (75.0 - V)
            if x >= self.x_descent_1:
                self.phase = "curve_down_1"
                
        elif self.phase == "curve_down_1":
            R_current = -self.R_curve
            thrust = self.mass * self.g * np.sin(gamma) + base_drag + 5000.0 * (75.0 - V)
            if gamma <= self.gamma_descent:
                self.phase = "descent_straight_1"
                
        elif self.phase == "descent_straight_1":
            R_current = np.inf
            thrust = self.mass * self.g * np.sin(gamma) + base_drag + 5000.0 * (75.0 - V)
            y_pull_out = self.R_curve * (1.0 - np.cos(np.abs(gamma)))
            if y <= y_pull_out:
                self.phase = "curve_level_ground"
                
        elif self.phase == "curve_level_ground":
            R_current = self.R_curve
            thrust = self.mass * self.g * np.sin(gamma) + base_drag + 5000.0 * (75.0 - V)
            if gamma >= 0.0:
                self.mass = self.mass_empty + self.mass_payload  
                self.phase = "curve_up_2"

        elif self.phase == "curve_up_2":
            R_current = self.R_curve
            thrust = 60000.0
            if gamma >= self.gamma_climb:
                self.phase = "climb_straight_2"

        elif self.phase == "climb_straight_2":
            R_current = np.inf
            thrust = self.mass * self.g * np.sin(gamma) + base_drag + 5000.0 * (65.0 - V)
            y_level_out = self.cruise_alt - self.R_curve * (1.0 - np.cos(gamma))
            if y >= y_level_out:
                self.phase = "curve_level_cruise_2"

        elif self.phase == "curve_level_cruise_2":
            R_current = -self.R_curve
            thrust = self.mass * self.g * np.sin(gamma) + base_drag + 5000.0 * (75.0 - V)
            if gamma <= 0.0:
                self.phase = "cruise_2"

        elif self.phase == "cruise_2":
            R_current = np.inf
            thrust = base_drag + 5000.0 * (75.0 - V)
            
            if x >= self.x_drop and self.mass > self.mass_empty:
                self.mass = self.mass_empty  
                
            if x >= self.x_descent_2:
                self.phase = "curve_down_2"

        elif self.phase == "curve_down_2":
            R_current = -self.R_curve
            thrust = self.mass * self.g * np.sin(gamma) + base_drag + 5000.0 * (75.0 - V)
            if gamma <= self.gamma_descent:
                self.phase = "descent_straight_2"

        elif self.phase == "descent_straight_2":
            R_current = np.inf
            thrust = self.mass * self.g * np.sin(gamma) + base_drag + 5000.0 * (75.0 - V)
            y_pull_out = self.R_curve * (1.0 - np.cos(np.abs(gamma)))
            if y <= y_pull_out:
                self.phase = "landing_flare"

        elif self.phase == "landing_flare":
            R_current = self.R_curve
            thrust = 5000.0
            if gamma >= 0.0:
                self.phase = "rollout"

        elif self.phase == "rollout":
            R_current = np.inf
            thrust = 0.0

        if self.phase in ["climb_straight_1", "climb_straight_2"]:
            gamma_error = self.gamma_climb - gamma
            lift_req = self.mass * self.g * np.cos(gamma) + 500000.0 * gamma_error
        elif self.phase in ["descent_straight_1", "descent_straight_2"]:
            gamma_error = self.gamma_descent - gamma
            lift_req = self.mass * self.g * np.cos(gamma) + 500000.0 * gamma_error
        elif self.phase in ["cruise_1", "cruise_2"]:
            gamma_error = 0.0 - gamma
            lift_req = self.mass * self.g * np.cos(gamma) + 500000.0 * gamma_error
        else:
            if np.isinf(R_current):
                centripetal_force = 0.0
            else:
                centripetal_force = self.mass * (V**2) / R_current
            lift_req = self.mass * self.g * np.cos(gamma) + centripetal_force
        
        if self.phase in ["ground_roll", "rollout"]:
            alpha_req = 0.0
            drag = q0 * self.S * self.CD0
            if self.phase == "rollout":
                drag += 15000.0  
            lift = q0 * self.S * self.CL0
        else:
            CL_req = lift_req / (q0 * self.S) if q0 > 0 else self.CL0
            alpha_req = (CL_req - self.CL0) / self.CL_alpha
            alpha_req = np.clip(alpha_req, np.radians(-10.0), np.radians(self.alpha_stall - 0.5))
            CD_req = self.CD0 + self.K * CL_req**2
            drag = q0 * self.S * CD_req
            lift = lift_req

        theta_rad = gamma + alpha_req
        
        net_fx = thrust * np.cos(theta_rad) - drag * np.cos(gamma) - lift * np.sin(gamma)
        net_fy = thrust * np.sin(theta_rad) + lift * np.cos(gamma) - drag * np.sin(gamma) - self.mass * self.g
        
        x_accel = net_fx / self.mass
        y_accel = net_fy / self.mass
        
        ground_phases = ["ground_roll", "curve_up_1", "curve_level_ground", "curve_up_2", "landing_flare", "rollout"]
        if y <= 0.0 and self.phase in ground_phases:
            if y_accel < 0: 
                y_accel = 0.0
            if v < 0:
                v = 0.0

        return [u, v, x_accel, y_accel]

    def get_plot_data(self, t_array, state_matrix):
        theta_history = []
        phase_history = []
        mass_history = []
        
        self.phase = "ground_roll"
        self.mass = self.mass_empty
        
        for i in range(len(t_array)):
            x = state_matrix[0, i]
            y = state_matrix[1, i]
            u = state_matrix[2, i]
            v = state_matrix[3, i]
            
            self.equations_of_motion(t_array[i], [x, y, u, v])
            
            gamma = np.arctan2(v, u) if u != 0 else 0.0
            V = np.sqrt(u**2 + v**2)
            q0 = 0.5 * self.rho * V**2 if V > 0 else 0.0
            
            if self.phase in ["ground_roll", "rollout"]:
                alpha_req = 0.0
            else:
                R_current = self.R_curve
                if self.phase in ["climb_straight_1", "climb_straight_2"]:
                    gamma_error = self.gamma_climb - gamma
                    lift_req = self.mass * self.g * np.cos(gamma) + 500000.0 * gamma_error
                elif self.phase in ["descent_straight_1", "descent_straight_2"]:
                    gamma_error = self.gamma_descent - gamma
                    lift_req = self.mass * self.g * np.cos(gamma) + 500000.0 * gamma_error
                elif self.phase in ["cruise_1", "cruise_2"]:
                    gamma_error = 0.0 - gamma
                    lift_req = self.mass * self.g * np.cos(gamma) + 500000.0 * gamma_error
                else:
                    if self.phase in ["climb_straight_1", "cruise_1", "descent_straight_1", "climb_straight_2", "cruise_2", "descent_straight_2", "rollout"]:
                        R_current = np.inf
                    centripetal_force = 0.0 if np.isinf(R_current) else self.mass * (V**2) / R_current
                    lift_req = self.mass * self.g * np.cos(gamma) + centripetal_force

                CL_req = lift_req / (q0 * self.S) if q0 > 0 else self.CL0
                alpha_req = (CL_req - self.CL0) / self.CL_alpha
                alpha_req = np.clip(alpha_req, np.radians(-10.0), np.radians(self.alpha_stall - 0.5))
            
            theta_history.append(np.degrees(gamma + alpha_req))
            phase_history.append(self.phase)
            mass_history.append(self.mass)
            
        return theta_history, phase_history, mass_history

def rollout_stop_event(t, state):
    u = state[2]
    return u - 2.0 if state[0] > 70000.0 else 1.0

rollout_stop_event.terminal = True
rollout_stop_event.direction = -1

sim = FlightSimulation()
initial_state = [0.0, 0.0, 0.0, 0.0]
time_span = [0, t_end]

solution = solve_ivp(
    fun=sim.equations_of_motion,
    t_span=time_span,
    y0=initial_state,
    events=rollout_stop_event,
    method='RK45',
    max_step=max_time_step 
)

t = solution.t
x = solution.y[0]
y = solution.y[1]
u = solution.y[2]
v = solution.y[3]

theta_arr, phase_arr, mass_arr = sim.get_plot_data(t, solution.y)

fig, axs = plt.subplots(3, 2, figsize=(14, 12))

axs[0, 0].plot(x, y, color='blue')
axs[0, 0].set_title('Flight Trajectory')
axs[0, 0].set_xlabel('Horizontal Distance (m)')
axs[0, 0].set_ylabel('Altitude (m)')
axs[0, 0].grid(True)

axs[0, 1].plot(t, y, color='green')
axs[0, 1].set_title('Altitude vs Time')
axs[0, 1].set_xlabel('Time (s)')
axs[0, 1].set_ylabel('Altitude (m)')
axs[0, 1].grid(True)

axs[1, 0].plot(t, theta_arr, color='red')
axs[1, 0].set_title('Pitch Angle vs Time')
axs[1, 0].set_xlabel('Time (s)')
axs[1, 0].set_ylabel('Pitch Angle (degrees)')
axs[1, 0].grid(True)

phase_dict = {
    "ground_roll": 0, "curve_up_1": 1, "climb_straight_1": 2, 
    "curve_level_cruise_1": 3, "cruise_1": 4, "curve_down_1": 5, 
    "descent_straight_1": 6, "curve_level_ground": 7, "curve_up_2": 8,
    "climb_straight_2": 9, "curve_level_cruise_2": 10, "cruise_2": 11,
    "curve_down_2": 12, "descent_straight_2": 13, "landing_flare": 14,
    "rollout": 15
}
phase_num = [phase_dict[p] for p in phase_arr]

axs[1, 1].plot(t, phase_num, color='purple', drawstyle='steps-post')
axs[1, 1].set_title('Flight Phase Transition')
axs[1, 1].set_xlabel('Time (s)')
axs[1, 1].set_ylabel('Phase Sequence')
axs[1, 1].grid(True)

axs[2, 0].plot(t, mass_arr, color='black', drawstyle='steps-post')
axs[2, 0].set_title('Aircraft Mass vs Time')
axs[2, 0].set_xlabel('Time (s)')
axs[2, 0].set_ylabel('Total Mass (kg)')
axs[2, 0].grid(True)

axs[2, 1].axis('off')

plt.tight_layout()
plt.show()