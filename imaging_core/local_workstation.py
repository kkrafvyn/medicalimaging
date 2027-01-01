"""Local research entrypoint; never expose to public networks."""
import os
from .persistent_api import create_app
app=create_app(os.environ.get('IMAGING_RESEARCH_DB','research.db'))
