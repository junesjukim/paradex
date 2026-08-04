try:
    from .isaac import Simulator as IsaacSimulator
except ImportError as _err:  # isaacgym is optional (not needed for MuJoCo)
    if getattr(_err, "name", None) != "isaacgym":
        raise  # a genuinely broken install must not be hidden
    IsaacSimulator = None