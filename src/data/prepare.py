"""
src/data/prepare.py
loads raw CSV, sets up features (yaw sin/cos, delta targets, dT),
drops bad rows, and returns clean DataFrames + column lists

called by: DATUM.py

energy-awareness, power_w, flight_phase, and gyro acceleration
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

# --------------------------------------------------
# ── power state  ──────────────────────────────────
# --------------------------------------------------

def add_power_feature(df: pd.DataFrame) -> pd.DataFrame:
    """
    adds 'power_w' = bat_volt * bat_current (Watts)
    falls back if columns are missing

    ArduPilot column names: BAT.Volt, BAT.Curr
    CSV uses: bat_volt, bat_curr
    """

    # column name variants
    volt_candidates = ['bat_volt', 'BAT.Volt', 'BATT.Volt', 'voltage']
    curr_candidates = ['bat_cur', 'bat_curr','bat_current', 'BAT.Curr', 'BATT.Curr', 'current']

    volt_col = next((c for c in volt_candidates if c in df.columns), None)
    curr_col = next((c for c in curr_candidates if c in df.columns), None)

    if volt_col and curr_col:
        df['power_w'] = (
            pd.to_numeric(df[volt_col], errors='coerce') *
            pd.to_numeric(df[curr_col], errors='coerce')
        ).fillna(0.0)
        print(f"[prepare] Power Range: "
            f"{df['power_w'].min():.1f} -- {df['power_w'].max():.1f} W")
    else:
        df['power_w'] = 0.0
        print("[prepare] power_w: battery columns not found → set to 0. "
            f"Available cols with 'bat'/'volt': "
            f"{[c for c in df.columns if any(k in c.lower() for k in ['bat','volt','curr'])]}")

    return df



# --------------------------------------------------
# ── flight phase classifier  ──────────────────────
# --------------------------------------------------

def _classify_phase(
    alt: pd.Series,
    cr: pd.Series,
    x_speed: pd.Series,
    window: int = 5,
) -> pd.Series:
    
    """
    0 = Ground (Zero risk, controller can sleep)
    1 = Takeoff / Hover-Climb (high structural load, transient risks)
    2 = VTOL Cruise / Loiter (medium-low risk, nominal bounds)
    3 = Fixed-Wing Forward Flight (high speed, aerodynamic lift, distinct tuning)
    4 = Landing / Approach (high dynamic risk, ground effect zone)
    """

    # 1. smooth out noise (CAUSAL trailing window: a centered window leaked k+1,k+2 into the phase feature)
    cr_smooth = cr.rolling(window, center=False, min_periods=1).mean()
    alt_smooth = alt.rolling(window, center=False, min_periods=1).mean()

    # 2. derive statistical thresholds from real flight bounds
    sigma = cr.std()
    climb_thresh = 0.5 * sigma      # upward trend
    descent_thresh = -0.5 * sigma   # downward trend

    # initialize all as unclassified (-1) to guarantee strict evaluation
    phase = pd.Series(-1, index=alt.index, dtype=np.int8)



    # --------------------------------------------------
    # ── masks ─────────────────────────────────────────
    # --------------------------------------------------
    """
    it's important to note two distinct profiles: fixed-wing and cruise. 
    fixed-wing means that it is acting as a traditional plane, 
    where the lift motors are completely shut off and use aerodynamics for lift

    cruise is the fallback, where the lift motors are actively being used
    """ 

    # --- phase 0: ground ---
    # must be close to zero altitude, and not actively climbing/descending
    ground_mask = (alt_smooth < 1.5) & (cr_smooth.abs() < 0.3)
    phase[ground_mask] = 0

    # --- phase 3: fixed-wing forward flight ---
    # high speed and high altitude take absolute priority over vertical rates
    fixed_wing_mask = (phase == -1) & (x_speed.abs() > 22.0) & (alt_smooth > 15.0)
    phase[fixed_wing_mask] = 3

    # --- phase 1: takeoff / vertical climb ---
    # positive vertical rate while not on the ground or in forward flight
    takeoff_mask = (phase == -1) & (cr_smooth > climb_thresh)
    phase[takeoff_mask] = 1

    # --- phase 4: landing / transition & descent ---
    # negative vertical rate while descending back toward the terrain
    landing_mask = (phase == -1) & (cr_smooth < descent_thresh)
    phase[landing_mask] = 4

    # --- phase 2: cruise / hover-loiter ---
    # anything remaining at altitude that isn't speeding forward or moving vertically
    cruise_mask = (phase == -1) & (alt_smooth >= 1.5)
    phase[cruise_mask] = 2

    # fallback safety catch
    phase[phase == -1] = 2

    # --- debug and distribution analysis ---
    counts = phase.value_counts().sort_index()
    labels = {0: 'ground', 1: 'takeoff', 2: 'cruise', 3: 'fixed_wing', 4: 'landing'}
    print("[prepare] Flight phase distribution:")
    for k, v in counts.items():
        pct = 100 * v / len(phase)
        print(f"  {labels.get(k, k):<10} {v:>5} rows  ({pct:.1f}%)")

    return phase


def add_flight_phase(df: pd.DataFrame) -> pd.DataFrame:
    """
    adds 'flight_phase' integer column (0=ground, 1=takeoff, 2=cruise, 3=fixed_wing, 4=landing)
    now requires bar_alt and bar_cr columns
    """
    # x_speed is the NORTH component of ground velocity (NED), not forward speed;
    # h_speed is the horizontal ground-speed magnitude and is what the phase logic needs.
    spd_col = 'h_speed' if 'h_speed' in df.columns else 'x_speed'
    if 'bar_alt' not in df.columns or 'bar_cr' not in df.columns or spd_col not in df.columns:
        print("[prepare] flight_phase: one or more required columns missing — skipped.")
        df['flight_phase'] = 2   # assume cruise
        return df

    df['flight_phase'] = _classify_phase(df['bar_alt'], df['bar_cr'], df[spd_col])
    return df
    


# --------------------------------------------------
# ── phase-aware Q weights for MPC ─────────────────
# --------------------------------------------------

def get_phase_Q_weights(phase: int, base_Q: list,
                        phase_weights: dict) -> list:
    """
    returns phase-specific Q weights for the MPC cost function

    phase_weights from mpc.yaml
    """
    phase_map = {0: 'ground', 1: 'takeoff', 2: 'cruise', 3: 'fixed_wing', 4:'landing'}
    label = phase_map.get(phase, 'cruise')
    pw = phase_weights.get(label, {})

    Q = list(base_Q)
    if 'Q_alt' in pw:
        Q[0] = float(pw['Q_alt'])   # bar_alt is index 0
    return Q



# --------------------------------------------------
# ── VTOL phase weights ────────────────────────────
# --------------------------------------------------
def get_phase_gamma(phase: int, phase_weights: dict,
                    default_gamma: float = 1.0) -> float:
    """returns the energy penalty weight gamma for the current flight phase"""
    phase_map = {0: 'ground', 1: 'takeoff', 2: 'cruise', 3: 'fixed_wing', 4:'landing'}
    label = phase_map.get(phase, 'cruise')
    return float(phase_weights.get(label, {}).get('gamma', default_gamma))



# --------------------------------------------------
# ── imu noise filtering ───────────────────────────
# --------------------------------------------------
def smooth_sensor_payload(df):
    # apply a short rolling window to clear vibration noise while preventing phase lag
    window_size = 5 
    for axis in ['x', 'y', 'z']:
        df[f'imu_{axis}_filt'] = df[f'imu_{axis}'].rolling(window=window_size, min_periods=1).mean()
    return df



# --------------------------------------------------
# ── prepare MPC data ──────────────────────────────
# --------------------------------------------------

def prepare_mpc_data(df: pd.DataFrame, cfg: SimpleNamespace):

    """
    loads raw CSV, sets up features (yaw sin/cos, delta targets, dT),
    drops bad rows, and returns clean DataFrames + column lists
    """
    # smooth raw IMU variables for high-frequency vibration noise
    print("[prepare] Smoothing high-frequency payloads...")
    df = smooth_sensor_payload(df)
    
    input_vars  = cfg.input_vars
    output_vars = list(cfg.output_vars)
    if "att_act_yaw" in output_vars:
        output_vars.remove("att_act_yaw")
        output_vars.extend([
            "yaw_sin",
            "yaw_cos"
        ])
    aux_vars    = cfg.aux_vars
    time_col    = cfg.time_col


    # --------------------------------------------------
    # ── sort and calculate dT ─────────────────────────
    # --------------------------------------------------

    df = df.sort_values(time_col).reset_index(drop=True)
    df["dT"] = df[time_col].diff().bfill()


    # --------------------------------------------------
    # ── drop rows w/ missing core columns ─────────────
    # --------------------------------------------------

    # drop pre-arm
    motor_cols = [c for c in getattr(cfg, 'motor_vars', input_vars) if c in df.columns]
    n_before = len(df)
    df = df[df[motor_cols].max(axis = 1) > 1050].reset_index(drop = True)
    
    print(f"[prepare] Pre-arm filter: dropped {n_before - len(df)} rows, "
        f"{len(df)} remaining")

    # collective lift command = mean of the lift motors (cascaded VTOL input set)
    if "lift_collective" in input_vars:
        _types = list(getattr(getattr(cfg, "vehicle_profile", None), "motor_types", []))
        _lift = [c for c, t in zip(getattr(cfg, "motor_vars", []), _types) if t == "lift"]
        df["lift_collective"] = df[_lift].mean(axis=1)
    
    # drop rows with missing core columns
    core_cols = [c for c in input_vars + output_vars if c in df.columns]
    n_before = len(df)
    df = df.dropna(subset=core_cols).reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("No data remains after dropping rows with missing core columns.")


    # -------------------------------------------------------------------------
    # Geodetic-to-Cartesian Projection (lat/long to meters NED)
    # -------------------------------------------------------------------------
    print("[prepare] Projecting geodetic Lat/Long coordinates to local Cartesian meters...")
    
    # establish local home coordinates from the launch point recorder row
    lat0 = np.radians(df['lat'].iloc[0])
    lon0 = np.radians(df['long'].iloc[0])
    
    # earth's radius
    R_earth = 6378137.0 
    
    lat_rad = np.radians(df['lat'])
    lon_rad = np.radians(df['long'])
    
    dlat = lat_rad - lat0
    dlon = lon_rad - lon0
    
    # precise physical mapping transformation to flat space meters
    df['north_pos'] = dlat * R_earth
    df['east_pos']  = dlon * R_earth * np.cos(lat0)

    # GPS fixes arrive at ~5 Hz and are held for ~2 rows at 10 Hz, so raw position
    # increments are 0 on every other row. Linearly interpolate between fixes.
    if getattr(cfg, "interpolate_gps", True):
        upd = (df[['lat', 'long']].diff().abs().sum(axis=1) > 0).to_numpy().copy()
        upd[0] = True
        fix = np.flatnonzero(upd)
        for c in ('north_pos', 'east_pos'):
            df[c] = np.interp(np.arange(len(df)), fix, df[c].to_numpy()[fix])
        print(f"[prepare] GPS fixes on {100 * upd.mean():.1f}% of rows -> position interpolated")
    
    print("     [projection] Local frame bounds:")
    print(f"    North: [{df['north_pos'].min():.2f}, {df['north_pos'].max():.2f}] m")
    print(f"    East : [{df['east_pos'].min():.2f}, {df['east_pos'].max():.2f}] m")


    # --------------------------------------------------
    # ── yaw sin/cos ───────────────────────────────────
    # --------------------------------------------------

    yaw_rad = np.radians(df["att_act_yaw"])
    df["yaw_sin"] = np.sin(yaw_rad)
    df["yaw_cos"] = np.cos(yaw_rad)


    # --------------------------------------------------
    # ── energy-awareness  ─────────────────────────────
    # --------------------------------------------------
    # power state
    df = add_power_feature(df)

    # normalize altitude
    if 'bar_alt' in df.columns:
        alt0 = df['bar_alt'].iloc[0]
        df['bar_alt'] = df['bar_alt'] - alt0
        print(f"[prepare] bar_alt normalized (offset {alt0:.3f}) → "
            f"range [{df['bar_alt'].min():.2f}, {df['bar_alt'].max():.2f}]")
        
    # flight phase
    df = add_flight_phase(df)


    # --------------------------------------------------
    # ── wind maps ─────────────────────────────────────
    # --------------------------------------------------

    DIR_MAP = {
        "N":    0,
        "NE":   45,
        "E":    90,
        "SE":   135,
        "S":    180,
        "SW":   225,
        "W":    270,
        "NW":   315
    }

    STRENGTH_MAP = {
        "Light":    1,
        "Moderate": 2,
        "Fresh":    3,
        "Strong":   4,
        "Gale":     5
    }

    df["windDirection_deg"] = (
        df["windDirection"]
        .astype(str)
        .str.strip()
        .map(DIR_MAP))

    df["windStrength_idx"] = (
        df["windStrength"]
        .astype(str)
        .str.strip()
        .map(STRENGTH_MAP))

    theta = np.deg2rad(df["windDirection_deg"])

    df["wind_x"] = (
        df["windSpeed"]
        * np.cos(theta))

    df["wind_y"] = (
        df["windSpeed"]
        * np.sin(theta))


    # --------------------------------------------------
    # ── normalized attitudes ──────────────────────────
    # --------------------------------------------------

    roll_offset = 0.0
    if 'att_act_roll' in df.columns:
        roll_offset = df['att_act_roll'].median()
        df['att_act_roll'] = df['att_act_roll'] - roll_offset
        df['att_act_roll'] = ((df['att_act_roll'] + 180) % 360) - 180

    if 'att_act_yaw' in df.columns:
        # yaw: just wrap to [-180, 180], don't subtract offset
        df['att_act_yaw'] = ((df['att_act_yaw'] + 180) % 360) - 180

    if 'att_act_pitch' in df.columns:
        # pitch is already in normal convention, just clip
        df['att_act_pitch'] = df['att_act_pitch'].clip(-60.0, 60.0)

    # commanded attitudes must share the SAME offset / wrapping as the measured attitudes
    if 'att_des_roll' in df.columns:
        df['att_des_roll'] = (((df['att_des_roll'] - roll_offset) + 180) % 360) - 180
    if 'att_des_pitch' in df.columns:
        df['att_des_pitch'] = df['att_des_pitch'].clip(-60.0, 60.0)

    print("[prepare] Attitude ranges after normalization:")

    for col in ['att_act_roll', 'att_act_pitch', 'att_act_yaw']:
        if col in df.columns:
            print(f"  {col}: [{df[col].min():.2f}, {df[col].max():.2f}]")


    # --------------------------------------------------
    # ── delta targets  ────────────────────────────────
    # --------------------------------------------------

    #  that is, Δx = x_{k+1} − x_k
    for var in output_vars:
        df[f"{var}_next"]  = df[var].shift(-1)
        df[f"delta_{var}"] = df[f"{var}_next"] - df[var]


    state_features  = output_vars
    features        = (input_vars + state_features + aux_vars + ["dT"])
    target_deltas   = [f"delta_{v}" for v in output_vars]

    print("\n===== REQUIRED COLS =====")
    print("Intial Features:", len(features))
    print("Targets :", len(target_deltas))


    # leakage guard
    assert not any(f.endswith("_next") for f in features), \
        "Leakage: a '_next' column snuck into FEATURES"


    # --------------------------------------------------
    # ── numeric and final NaN drop ────────────────────
    # --------------------------------------------------

    all_cols = features + target_deltas
    df[all_cols] = df[all_cols].apply(pd.to_numeric, errors = "coerce")

    for c in features:
        n = df[c].isna().sum()

        if n > 0:
            print(
                f"{c}: {n}/{len(df)} NaNs"
            )

    df = df.dropna(subset = all_cols).reset_index(drop = True)

    print("Feature matrix shape:")
    print(df[features].shape)
    print("Target matrix shape:")
    print(df[target_deltas].shape)

    return df, features, output_vars, target_deltas