"""Headless extraction of original parameter functions; no GUI dependency."""
import json
import os
_DIR=os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH=os.path.join(_DIR,"pid_params.json")
PARAM_DEFS = [('速度环 Speed', 'speed_kp', 'Kp', 0.0, 5.0, 0.01, 3.5), ('速度环 Speed', 'speed_ki', 'Ki', 0.0, 5.0, 0.01, 1.5), ('速度环 Speed', 'speed_kd', 'Kd', 0.0, 5.0, 0.01, 0.0), ('速度环 Speed', 'speed_p_lpf', 'P项低通τ s', 0.0, 1.0, 0.01, 0.4), ('速度环 Speed', 'speed_limit', '加速度限幅', 0.0, 10.0, 0.01, 3.0), ('速度环 Speed', 'speed_i_limit', '积分限幅', 0.0, 10.0, 0.01, 1.3), ('平衡环 Balance', 'balance_kp', 'Kp', 0.0, 20.0, 0.01, 2.0), ('平衡环 Balance', 'balance_kd', 'Kd', 0.0, 20.0, 0.01, 0.0), ('平衡环 Balance', 'balance_limit', '力矩限幅', 0.0, 20.0, 0.01, 10.0), ('平衡环 Balance', 'pitch_lever_gain', '俯仰力臂增益', 0.0, 0.3, 0.01, 0.08), ('转向环 Yaw', 'yaw_kp', 'Kp', 0.0, 5.0, 0.01, 0.0), ('转向环 Yaw', 'yaw_ki', 'Ki', 0.0, 10.0, 0.01, 0.0), ('转向环 Yaw', 'yaw_kd', 'Kd', 0.0, 5.0, 0.01, 0.0), ('转向环 Yaw', 'yaw_i_limit', '积分限幅', 0.0, 10.0, 0.01, 2.0), ('转向环 Yaw', 'yaw_limit', '输出限幅', 0.0, 10.0, 0.01, 5.0), ('物理参数 Physics', 'body_mass', '机体质量 kg', 0.5, 10.0, 0.01, 3.0), ('物理参数 Physics', 'gravity', '重力加速度', 5.0, 15.0, 0.01, 9.8), ('物理参数 Physics', 'pitch_comp', '俯仰前馈除数', 10.0, 200.0, 0.01, 85.0)]

def get_defaults() -> dict:
    return {name: default for _, name, _, _, _, _, default in PARAM_DEFS}

def load_config(path: str=DEFAULT_CONFIG_PATH) -> dict:
    """从 JSON 加载参数, 缺失的用默认值填充"""
    defaults = get_defaults()
    if os.path.isfile(path):
        try:
            with open(path, 'r') as f:
                defaults.update(json.load(f))
        except Exception:
            pass
    return defaults

def apply_params(speed_ctrl, balance_ctrl, yaw_ctrl, params: dict):
    """将参数字典应用到控制器对象"""
    speed_ctrl.kp = params.get('speed_kp', speed_ctrl.kp)
    speed_ctrl.ki = params.get('speed_ki', speed_ctrl.ki)
    speed_ctrl.kd = params.get('speed_kd', speed_ctrl.kd)
    speed_ctrl.p_lpf_tau = params.get('speed_p_lpf', speed_ctrl.p_lpf_tau)
    speed_ctrl.output_limit = params.get('speed_limit', speed_ctrl.output_limit)
    speed_ctrl.i_limit = params.get('speed_i_limit', speed_ctrl.i_limit)
    balance_ctrl.kp = params.get('balance_kp', balance_ctrl.kp)
    balance_ctrl.kd = params.get('balance_kd', balance_ctrl.kd)
    balance_ctrl.output_limit = params.get('balance_limit', balance_ctrl.output_limit)
    balance_ctrl.pitch_lever_gain = params.get('pitch_lever_gain', balance_ctrl.pitch_lever_gain)
    yaw_ctrl.kp = params.get('yaw_kp', yaw_ctrl.kp)
    yaw_ctrl.ki = params.get('yaw_ki', yaw_ctrl.ki)
    yaw_ctrl.kd = params.get('yaw_kd', yaw_ctrl.kd)
    yaw_ctrl.i_limit = params.get('yaw_i_limit', yaw_ctrl.i_limit)
    yaw_ctrl.output_limit = params.get('yaw_limit', yaw_ctrl.output_limit)
    try:
        import vmc
        vmc.BODY_MASS = params.get('body_mass', vmc.BODY_MASS)
        vmc.GRAVITY = params.get('gravity', vmc.GRAVITY)
        vmc.PITCH_CONTROL_COMPENSATION = params.get('pitch_comp', vmc.PITCH_CONTROL_COMPENSATION)
    except ImportError:
        pass
