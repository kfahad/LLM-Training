r"""Touch all three libraries in one go — build a DataFrame, compute stats, and save a chart.

Practice for: ../../docs/phase-0/01-python-for-ml.md  (0.2 — Python for ML)
Read that doc's Practice Activity section, then implement below.

TASK
----
Make a pandas DataFrame of 10 rows with `name` and `score` columns (any made-up data). Print the mean and max score using pandas methods. Add a `normalized` column scaled to [0, 1] (hint: `(score - min) / (max - min)`). Then plot a matplotlib bar chart of name vs score and save it with `plt.savefig(...)` to a PNG.

DONE WHEN
---------
The script prints the mean and max, the `normalized` column lands in [0, 1] with at least one 0 and one 1, and a PNG bar chart file actually exists on disk after running.

STRETCH (optional)
------------------
Sort the bars descending by score and color the single highest bar differently from the rest.

Implement it yourself first — no peeking at a reference solution.
"""


def main() -> None:
    # TODO: implement the activity described above.
    raise NotImplementedError("Delete this and write your solution.")


if __name__ == "__main__":
    main()
