"""Partial A5 cross-checks using fixed, named local libraries and literal arguments.
No dynamic imports, benchmark code execution or eval of model output.
"""

import ast
import posixpath
from collections.abc import Hashable
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import distance
from sklearn.utils.multiclass import is_multilabel
from followup.collect import CACHE, HERE
import warnings

# Only meaningful for the literal argument types in this panel.
LIBRARY = {
    "numpy": {
        name: getattr(np, name)
        for name in ["any", "allclose", "array_equiv", "isscalar", "iscomplexobj"]
    },
    "scipy": {
        "issparse": sparse.issparse,
        "isspmatrix": sparse.isspmatrix,
        "is_valid_dm": distance.is_valid_dm,
        "is_valid_y": distance.is_valid_y,
    },
    "pandas": {
        **{
            k: getattr(pd.api.types, k)
            for k in [
                "is_categorical_dtype",
                "is_datetime64_dtype",
                "is_timedelta64_dtype",
                "is_number",
                "is_named_tuple",
                "is_array_like",
            ]
            if hasattr(pd.api.types, k)
        },
        "isna": pd.isna,
    },
    "scikit-learn": {"is_multilabel": is_multilabel},
}
RULE = {
    "babel": {
        "in_range_list": lambda x, p: int(x) == x and any(a <= x <= b for a, b in p),
        "within_range_list": lambda x, p: any(a <= x <= b for a, b in p),
    },
    "setuptools": {
        "same_path": lambda a, b: posixpath.normpath(a) == posixpath.normpath(b)
    },
    "dask": {"ishashable": lambda x: isinstance(x, Hashable)},
    "jinja2": {
        "modifies_known_mutable": lambda obj, name: (
            (type(obj), name) in {(dict, "clear"), (list, "append")}
        )
    },
}


def adjudicate(project, task, call):
    name = task.split("#")[-1]
    expr = ast.parse(call, mode="eval").body
    args = [ast.literal_eval(x) for x in expr.args]
    kw = {k.arg: ast.literal_eval(k.value) for k in expr.keywords}
    for kind, ref in [("installed", LIBRARY), ("subset_rule", RULE)]:
        if name in ref.get(project, {}):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    v = ref[project][name](*args, **kw)
                if isinstance(v, (bool, np.bool_)):
                    return kind, int(v)
                return "non_boolean", None
            except (ValueError, TypeError) as e:
                return type(e).__name__, None
    return "unsupported", None


if __name__ == "__main__":
    d = pd.read_csv(CACHE / "validation.csv")
    d[["kind", "reference"]] = [
        adjudicate(r.project, r.task, r.call) for r in d.itertuples()
    ]
    d.reference = pd.to_numeric(d.reference)
    print(d.kind.value_counts())
    print(
        d.loc[
            d.reference.notna() & (d.reference != d.gold),
            ["task", "example", "reference", "gold"],
        ]
    )
    d[["fingerprint", "kind", "reference"]].to_csv(HERE / "checks.csv", index=False)
