import os
import sys

# let the tests import the top level modules (pose, engine, ...) no matter where pytest is run from
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
