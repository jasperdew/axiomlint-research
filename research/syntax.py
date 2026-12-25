from controls import data, Engine, sys, P, pd


def run(path, label):
    eng = Engine(path)
    rows = list(data())
    rows.sort(key=lambda r: len(r["spec"]) + r["chars"])
    for mode, op in [("positive", ""), ("negative", "not ")]:
        for k in range(0, len(rows), 16):
            batch = rows[k : k + 16]
            prompts = [
                eng.chat(
                    "Specification: "
                    + x["spec"]
                    + "\nComplete the unit test according to the specification. Choose True or False.",
                    "assert (" + op + x["call"] + ") ==",
                )
                for x in batch
            ]
            s, _ = eng.forward(prompts, [" True", " False"])
            for r, (a, b) in zip(batch, s):
                r[mode] = a - b
        print(label, mode, len(rows), flush=True)
        pd.DataFrame(rows).drop(columns=["call", "spec"]).to_csv(
            P / (label + "_syntax.csv"), index=False
        )


if __name__ == "__main__":
    run(*sys.argv[1:])
