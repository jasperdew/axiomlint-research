"""Numerically compare every regenerated tracked CSV against the checkout."""

from io import BytesIO
from subprocess import check_output
import pandas as pd

if __name__ == "__main__":
    files = (
        check_output(["git", "ls-files", "research/*.csv", "followup/*.csv"])
        .decode()
        .splitlines()
    )
    for path in files:
        old = pd.read_csv(BytesIO(check_output(["git", "show", "HEAD:" + path])))
        new = pd.read_csv(path)
        pd.testing.assert_frame_equal(
            old,
            new,
            check_dtype=False,
            check_exact=False,
            atol=1e-7,
            rtol=1e-7,
            obj=path,
        )
    print(f"{len(files)} CSV files match the committed reference to tolerance")
