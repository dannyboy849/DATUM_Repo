"""
src/utils/vehicle.py

UAS-type selection and motor/input configuration
prompts user at runtime OR reads from cfg.vehicle_type if its already set

supports: quadcopter | hexacopter | vtol
"""

import traceback
from pathlib import Path
from types import SimpleNamespace

# --------------------------------------------------
# ── UAS profiles ──────────────────────────────────
# --------------------------------------------------
# each profile defines:
#   motor_channels : list of PWM output column names in the CSV
#   n_motors       : int
#   has_transition : bool  (VTOL only. considers hover vs fixed-wing mode)
#   extra_inputs   : non-motor control channels (tilt servo)


VEHICLE_PROFILES = {
    "quadcopter": {
        "motor_channels": ["RCOU_1", "RCOU_2", "RCOU_3", "RCOU_4"],
        "n_motors":       4,
        "u_min": [1000]*4,
        "u_max": [2000]*4,
        "has_transition": False,
        "motor_types": [
            "lift",
            "lift",
            "lift",
            "lift"
        ],
    },

    "vtol": {
        "motor_channels": ["RCOU_1", "RCOU_2", "RCOU_3", 
                           "RCOU_4", "RCOU_5"],
        "n_motors":       5,
        # MPC inputs (cascaded): pusher PWM, COLLECTIVE lift PWM (mean of the 4 lift motors, which are 99%
        # correlated in the logs so individual motors are not identifiable), and the commanded roll/pitch [deg]
        # that the autopilot's inner loop tracks. motor_channels stay the raw logged motor outputs.
        "input_channels": ["RCOU_1", "lift_collective", "att_des_roll", "att_des_pitch"],
        "input_types":    ["pusher", "lift", "att_cmd", "att_cmd"],
        "u_min": [1000, 1000, -35.0, -15.0],
        "u_max": [2000, 2000,  35.0,  25.0],
        "has_transition": True,
        "motor_types": [
            "pusher",
            "lift",
            "lift",
            "lift",
            "lift"
        ],

    },

    "px4_quad": {
        "motor_channels": ["RCOU_1", "RCOU_2", "RCOU_3", "RCOU_4"],
        "n_motors":       4,
        # px4 offboard attitude interface (SET_ATTITUDE_TARGET): collective thrust, mapped to 1000..2000 so it
        # shares the pwm conventions of the vtol lift input, and the roll/pitch targets [deg]; heading is held
        "input_channels": ["thrust_pwm", "att_des_roll", "att_des_pitch"],
        "input_types":    ["lift", "att_cmd", "att_cmd"],
        "u_min": [1050, -25.0, -25.0],
        "u_max": [2000,  25.0,  25.0],
        "has_transition": False,
        "motor_types": ["lift", "lift", "lift", "lift"],
    },

    "hexacopter": {
        "motor_channels": ["RCOU_1", "RCOU_2", "RCOU_3",
                           "RCOU_4", "RCOU_5", "RCOU_6"],
        "n_motors":       6,
        "u_min": [1000]*6,
        "u_max": [2000]*6,
        "has_transition": False,
        "motor_types": [
            "lift",
            "lift",
            "lift",
            "lift",
            "lift",
            "lift"
        ],
    },
}


MENU = {
    "1": "quadcopter",
    "2": "hexacopter",
    "3": "vtol",
}

AERO_PARAMS = {
    'vehicle': {
        'profile': 'ONSSI-320', 
        'mass_kg': 21.5, 
        'mean_chord_m': 0.34
    },
    'fw': {
        'cd0': 0.0142, 
        'k': 0.0380, 
        'eta': 0.7494, 
        'uses_reynolds': True, 
        'reynolds_ref': 537739.8,
        'val_mape': 26.6079,
    },
    'vtol': {
        'model': 'phys_v1',
        'p_idle_w': 324.6811,
        'k_lift_w': 589.8526,
        'k_lift_v_w_per_ms': 2.24578e-09,
        'k_drag_w_per_ms3': 2.17194e-14,
        'k_push_w': 234.3776,
        'lift_exp': 1.0,
        'lift_min': 0.2788,
        'lift_span': 0.6437,
        'rmse_w': 94.1513,
        'val_mape': 8.9823,
    },
    'battery': {
        'capacity_ah': 27.0, 
        'voltage_nominal_v': 44.4, 
        'avionics_power_w': 50.0, 
        'wing_area_m2': 0.8, 
        'rho_kgm3': 1.225, 
        'mu_pa_s': 1.81e-5
    },
    'rft_scenario': {
        'target_ground_speed_mps': 21.0, 
        'vtol_lift_proxy': 0.25, 
        'vtol_airspeed_mps': 5.0, 
        'vtol_pusher_proxy': 0.0
    }
}


def select_vehicle(cfg: SimpleNamespace) -> str:

    """
    auto-detects vehicle type by inspecting the CSV for RCOU columns

    falls back to cfg.vehicle_type or manual prompt if detection fails
    """

    # 1. attempt auto-detection from dataset headers
    try:
        train_file = str(getattr(cfg.dataset, "train_file", "")).lower()
        if "px4_quad" in train_file:
            print(f"[vehicle] Auto-detected PX4 quadrotor from filename: '{cfg.dataset.train_file}'")
            return "px4_quad"
        elif "vtol" in train_file:
            print(f"[vehicle] Auto-detected VTOL from filename: '{cfg.dataset.train_file}'")
            return "vtol"
        elif "hex" in train_file:
            print(f"[vehicle] Auto-detected Hexacopter from filename: '{cfg.dataset.train_file}'")
            return "hexacopter"
        elif "quad" in train_file:
            print(f"[vehicle] Auto-detected Quadcopter from filename: '{cfg.dataset.train_file}'")
            return "quadcopter"
    except Exception:  # noqa: BLE001, S110
        pass
    

    # 2. read-only header line of CSV to count RCOU columns
    try:
        # resolve data directory path safely as Path object
        data_dir = Path(cfg.paths.data_processed)
        file_name = cfg.dataset.train_file
        train_path = data_dir / file_name

        # if running from a subfolder, try project-root relative path
        if not train_path.exists():
            train_path = Path(__file__).resolve().parents[2] / data_dir / file_name

        if train_path.exists() and train_path.is_file():
            with open(train_path, "r", encoding="utf-8") as f:
                header_line = f.readline()

            headers = [col.strip().strip('"').strip("'") for col in header_line.split(",")]
            rcou_cols = [c for c in headers if c.startswith("RCOU_")]
            n_motors = len(rcou_cols)

            for v_type, profile in VEHICLE_PROFILES.items():
                if profile["n_motors"] == n_motors:
                    print(f"[vehicle] Auto-detected {n_motors} RCOU motors in CSV -> Selected: {v_type}")
                    return v_type

            print(f"[vehicle] Found {n_motors} RCOU motors, but no matching profile in VEHICLE_PROFILES.")
    except Exception as e:  # noqa: BLE001
        print(f"[vehicle] Auto-detection error: {e}")
        traceback.print_exc()



    # 3. fallback to config preset
    preset = getattr(cfg, "vehicle_type", None)
    if preset and preset.lower() in VEHICLE_PROFILES:
        print(f"[vehicle] Using vehicle type from config: {preset.lower()}")
        return preset.lower()


    # 4. manual prompt
    print("This script supports Quadrotor, Hexacopter, and VTOL configurations.")
    print("\n" + "="*50)
    print("  Select vehicle type:")
    print("    1 — Quadcopter")
    print("    2 — Hexacopter")
    print("    3 — VTOL")
    print("="*50)
    
    while True:
        choice = input("  Enter 1, 2, or 3: ").strip()
        if choice in MENU:
            vtype = MENU[choice]
            print(f"[vehicle] Selected: {vtype}")
            return vtype
        print("  Invalid choice. Please enter 1, 2, or 3.")


def get_vehicle_profile(vehicle_type: str) -> dict:
    if vehicle_type not in VEHICLE_PROFILES:
        raise ValueError(f"Unknown vehicle type: '{vehicle_type}'. "
                         f"Choose from: {list(VEHICLE_PROFILES)}")
    return VEHICLE_PROFILES[vehicle_type]



def apply_vehicle_to_cfg(cfg, vehicle_type):

    """
    overwrites cfg.input_vars and cfg.vehicle_profile with UAV-specific
    motor channels + any extra input channels
    """

    profile = VEHICLE_PROFILES[vehicle_type]

    cfg.mpc.u_min = profile["u_min"]
    cfg.mpc.u_max = profile["u_max"]

    cfg.motor_vars = list(profile["motor_channels"])
    cfg.input_vars = list(profile.get("input_channels", profile["motor_channels"]))
    cfg.input_types = list(profile.get("input_types", profile["motor_types"]))

    cfg.vehicle_profile = SimpleNamespace(
        **profile
    )

    cfg.vehicle_type = vehicle_type

    print(f"[vehicle] Input channels ({len(cfg.input_vars)}): {cfg.input_vars}")
    return cfg