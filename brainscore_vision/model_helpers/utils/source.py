import sys
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_file_location


def load_source(name, path):
    """
    Run the Python file at this path as the module of this name, and return the module.

    Does what `imp.load_source` did, which Python 3.12 removed:
    - the module is in `sys.modules` under its name, so that a pickled model finds its classes there;
    - a second load under the same name runs in the same module object and keeps the names that the file does not set;
    - a first load that fails leaves no module behind.
    """
    spec = spec_from_file_location(name, path, loader=SourceFileLoader(name, path))
    module = module_from_spec(spec)
    is_loaded = name in sys.modules
    if is_loaded:
        attributes = {key: value for key, value in vars(module).items() if key != '__doc__'}
        module = sys.modules[name]
        vars(module).update(attributes)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if not is_loaded:
            sys.modules.pop(name, None)
        raise
    return sys.modules[name]
