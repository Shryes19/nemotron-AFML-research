"""Fetch AppWorld's published experiment outputs v0.1.3 (docs/APPWORLD.md).

`appworld download experiment-outputs` in the PyPI release (0.1.3.post1) fetches v0.1.0, whose
folder layout the importer doesn't read. v0.1.3 is on the same S3 bucket; this unpacks it with the
package's own decryption (password and salt from appworld.common.constants). Keep the PyPI
release and its `appworld download data` (data 0.1.0): replaying the 0.1.3 runs against that data
reproduces their outputs (all but random access tokens), which the branched states rely on.

    APPWORLD_ROOT=~/appworld ~/aw-venv/bin/python scripts/appworld_fetch_outputs.py
"""
import os
import sys
import tempfile
import urllib.request

from appworld.common.constants import PASSWORD, SALT
from appworld.common.utils import unpack_bundle

URL = "https://s3.us-west-2.amazonaws.com/appworld.dev/experiment-outputs-0.1.3.bundle"


def main():
    root = os.environ.get("APPWORLD_ROOT", ".")
    dest = os.path.join(root, "experiments", "outputs")
    if os.path.isdir(os.path.join(dest, "legacy_react_code_agent")):
        print("outputs 0.1.3 already in", dest)
        return 0
    os.makedirs(dest, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".bundle", delete=False) as tmp:
        print("downloading", URL)
        urllib.request.urlretrieve(URL, tmp.name)
    unpack_bundle(tmp.name, dest, PASSWORD, SALT)
    os.remove(tmp.name)
    print("unpacked into", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
