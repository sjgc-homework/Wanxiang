"""Check the fixed driver using public dates as a mock external evaluation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import numpy as np
import pandas as pd
import solution
from evaluate import cases

HERE = Path(__file__).resolve().parent


def main():
    df = pd.read_csv(HERE / "train.csv", parse_dates=["time"])
    train = df[df.time < "2025-11-30"]
    models = solution.fit(train)
    input_h, input_f = [], []
    examples = list(cases(df, 333, 365, 8))
    for j, (site, h, f, _) in enumerate(examples):
        cid = site + f"{1+j%4:02d}"
        input_h.append(h.assign(case_id=cid))
        input_f.append(f.assign(case_id=cid))

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        train.to_csv(root / "train.csv", index=False)
        pd.concat(input_h).to_csv(root / "history.csv", index=False)
        pd.concat(input_f).to_csv(root / "forecast.csv", index=False)
        subprocess.run([sys.executable, str(HERE / "run.py"), ".", "out.csv"], cwd=root,
                       check=True)
        out = pd.read_csv(root / "out.csv", parse_dates=["time"])
        assert len(out) == 1152 and out.case_id.nunique() == 12
        assert out.groupby("case_id").size().eq(96).all()
        # Reverse order and compare every value and timestamp with the CLI.
        for frame in reversed(input_f):
            cid = frame.case_id.iat[0]
            _, h, f, _ = examples[next(i for i, a in enumerate(input_f)
                                      if a.case_id.iat[0] == cid)]
            pred = solution.predict(models, h, f)
            actual = out.loc[out.case_id == cid]
            np.testing.assert_array_equal(actual.time.to_numpy(), f.time.to_numpy())
            np.testing.assert_allclose(actual.prediction_mw, pred, rtol=1e-10, atol=1e-10)
    print("OK: 12 public mock cases, 1152 points. Driver and reverse replay agree.")


if __name__ == "__main__":
    main()
