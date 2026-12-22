"""Report availability without importing hardware or simulator interfaces."""
from __future__ import annotations
import importlib.metadata
import importlib.util
import json
import platform
import sys

def environment_report():
    modules = {'numpy':'numpy','cv2':'opencv-python','scipy':'scipy','rospy':None,'PyKDL':None,'pyk4a':'pyk4a','serial':'pyserial','isaacsim':None}
    found = {}
    for module, distribution in modules.items():
        try: available = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError): available = False
        version = None
        if distribution:
            try: version = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError: pass
        found[module] = {'available':available,'distribution_version':version}
    return {'python':sys.version,'platform':platform.platform(),'modules':found,
            'hardware_interfaces_constructed':False,'simulator_started':False,
            'qualification':'Availability is not a validated historical runtime or asset closure.'}

if __name__ == '__main__':
    print(json.dumps(environment_report(), indent=2))
