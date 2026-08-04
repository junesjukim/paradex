try:
    from .isaac import Simulator as IsaacSimulator
except ImportError:  # isaacgym is an optional dependency (not needed for MuJoCo)
    IsaacSimulator = None