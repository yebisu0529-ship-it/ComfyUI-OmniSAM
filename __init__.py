from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


_ROOT = Path(__file__).resolve().parent
_added_path = str(_ROOT) not in sys.path
if _added_path:
    sys.path.insert(0, str(_ROOT))

try:
    if __package__ and __package__ in sys.modules:
        from .comfyui.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    else:
        _spec = spec_from_file_location(f"{__name__}_comfyui", _ROOT / "comfyui" / "__init__.py")
        _module = module_from_spec(_spec)
        sys.modules[_spec.name] = _module
        try:
            _spec.loader.exec_module(_module)
        except BaseException:
            del sys.modules[_spec.name]
            raise
        NODE_CLASS_MAPPINGS = _module.NODE_CLASS_MAPPINGS
        NODE_DISPLAY_NAME_MAPPINGS = _module.NODE_DISPLAY_NAME_MAPPINGS
finally:
    if _added_path:
        sys.path.remove(str(_ROOT))

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
