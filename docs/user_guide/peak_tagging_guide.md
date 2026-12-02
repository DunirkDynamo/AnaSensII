# Peak Tagging (Pipeline)

Peak tagging is an optional feature in the main analysis pipeline.
When enabled, each detected peak can be assigned to a named peak group
based on its detected peak location (`peak_potentials`).

## How To Use In GUI

1. In the Pipeline tab, check **Enable peak tagging**.
2. Click **Set Peak Tags**.
3. In the popup, click **Add Peak** to add one rule row.
4. Enter:
   - peak name
   - minimum peak location
   - maximum peak location
5. Use the checkbox next to each row to mark rules for deletion.
6. Use **Select All** / **Unselect All** as needed, then click **Delete Selected**.
7. Click **OK** to save rules and run the pipeline.

You can also load rules from JSON in two ways:
- Pipeline tab: **Load From JSON...**
- Peak dialog: **Load From JSON...**

## JSON Shape

Use a `peak_tagging` object with `enabled` plus a `windows` array:

```json
{
  "peak_tagging": {
    "enabled": true,
    "windows": [
      {
        "name": "Calibrant",
        "min_location": -0.32,
        "max_location": -0.12
      },
      {
        "name": "Signal",
        "min_location": 0.06,
        "max_location": 0.28
      }
    ]
  }
}
```

Accepted aliases for the window list are also supported: `peak_groups` and `peak_tags`.

## Overlap Resolution (Important)

If peak windows overlap and a detected peak location falls in multiple windows,
the pipeline assigns the peak to the window whose center value is closest to the
found peak location.

Window center is:

$$
center = \frac{min\_location + max\_location}{2}
$$

For each overlapping window, the absolute distance is computed:

$$
|peak\_x - center|
$$

The smallest distance wins.

## Output Table Behavior

When peak tagging is enabled, extracted peak tables include a `peak_group` column.
Peaks that do not match any configured window are exported with an empty `peak_group` value.
